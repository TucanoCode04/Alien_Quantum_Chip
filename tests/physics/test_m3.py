"""M3: blockade law and exchange coupling J (Notes §7.1, spec §5.1, §5.4b).

Two kinds of tests:
  * an independent BRUTE-FORCE reference: the Lindblad equation integrated numerically (solve_ivp) in the
    qubit frames, with the FULL exchange J at all times (no near/far split, no blocks, no chunks), compared
    with the engine on 2–3 qubits;
  * SIGNATURE tests: the effects teams should be able to see (blockade misses, line shift, swaps, avoided
    crossing, CZ physics at |11>↔|20>).
"""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from qhack.physics.couplings import split_exchange, zz_formula
from qhack.physics.engine import _envelope, run_operations, simulate_density_matrix
from qhack.physics.params import BaseParams

TWO_PI = 2 * math.pi


def chip(n=2, j=0.0, blockade=(), t1=None, t2=None, cut=20.0, pairs=None):
    """A small test chip: qubits with dev-like parameters, coupled in a chain (or `pairs`).

    Frequencies chosen WITHOUT next-nearest-neighbour collisions (f_0 far from f_2 and f_2 + α_2): effects
    through two far couplings (~J²/Δ) are neglected by the engine (couplings.py), so a collision such as
    |101> ≈ |002> would show up here as a ~2e-2 "error" that is really that neglected physics."""
    base = [
        (5.1183, -0.214, 0.42, 0.061),
        (4.9671, -0.221, 0.45, 0.055),
        (5.2359, -0.211, 0.37, 0.048),
    ]
    qubits = [
        {"f_max_ghz": f, "alpha_ghz": a, "asym": d, "drive_ghz_per_au": k, "t1_us": t1, "t2_us": t2}
        for f, a, d, k in base[:n]
    ]
    pairs = pairs if pairs is not None else [[i, i + 1] for i in range(n - 1)]
    return BaseParams.model_validate(
        {
            "qubits": qubits,
            "cz_pairs": pairs,
            "exchange": [[a, b, j] for a, b in pairs] if j else [],
            "blockade": [list(x) for x in blockade],
            "exchange_cut": cut,
        }
    )


def flux_for(p: BaseParams, q: int, f_target: float) -> float:
    """Flux (in [0, 0.5]) that puts qubit q at frequency f_target (GHz)."""
    qp = p.qubits[q]
    return brentq(lambda x: qp.frequency_ghz(x) - f_target, 0.0, 0.5)


def pulse(q, amp, f, T=40.0, phase=0.0, drag=0.0):
    return {"op": "pulse", "qubit": q, "amplitude": amp, "frequency_ghz": f, "duration_ns": T,
            "phase_rad": phase, "drag": drag}  # fmt: skip


def pi_amp(p, q, T=40.0):
    return 1 / (2 * 0.535335 * T * p.qubits[q].drive_ghz_per_au)


# ------------------------------------------------------------------ brute-force reference


def brute_force(p: BaseParams, ops: list[dict]) -> np.ndarray:
    """Integrate dρ/dt = −i[H(t), ρ] + Σ D[L]ρ in the qubit frames (each qubit at its own f_max), with the
    full exchange J (b_a† b_b e^{i(ω_a−ω_b)t} + h.c.) at all times. Independent of the engine's tricks."""
    n, lv = p.n_qubits, p.n_levels
    b1 = np.diag(np.sqrt(np.arange(1, lv)), 1).astype(complex)
    eye = np.eye(lv)

    def op_on(o, q):
        mats = [o if i == q else eye for i in range(n)]
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    b = [op_on(b1, q) for q in range(n)]
    num = [x.conj().T @ x for x in b]
    dim = lv**n
    wref = [TWO_PI * q.f_max_ghz for q in p.qubits]
    chi = {}
    for i, j, ghz in [*p.zz, *p.blockade]:
        chi[(i, j)] = chi.get((i, j), 0.0) + TWO_PI * ghz
    jumps = []
    for q, qp in enumerate(p.qubits):
        if qp.gamma1:
            jumps.append(math.sqrt(qp.gamma1) * b[q])
        if qp.gamma_phi:
            jumps.append(math.sqrt(2 * qp.gamma_phi) * num[q])
    flux = [0.0] * n
    rho = np.zeros((dim, dim), complex)
    rho[0, 0] = 1

    def static_h():
        h = np.zeros((dim, dim), complex)
        for q, qp in enumerate(p.qubits):
            d = TWO_PI * (qp.frequency_ghz(flux[q]) - qp.f_max_ghz)
            h += d * num[q] + TWO_PI * qp.alpha_ghz / 2 * (num[q] @ num[q] - num[q])
        for (i, j), c in chi.items():
            h += c * num[i] @ num[j]
        return h

    def evolve(rho, t0, t1, drive=None):
        h0 = static_h()
        ex = [(TWO_PI * jg, b[a].conj().T @ b[bb], wref[a] - wref[bb]) for a, bb, jg in p.exchange]

        def rhs(t, y):
            r = y.reshape(dim, dim)
            h = h0.copy()
            for jj, op, w in ex:
                term = jj * op * np.exp(1j * w * t)
                h += term + term.conj().T
            if drive:
                k, e_fn, delta, phase = drive
                e = e_fn(t - t0)
                term = 0.5 * e * np.exp(-1j * (delta * t - phase)) * b[k].conj().T
                h += term + term.conj().T
            out = -1j * (h @ r - r @ h)
            for L in jumps:
                ld = L.conj().T @ L
                out += L @ r @ L.conj().T - 0.5 * (ld @ r + r @ ld)
            return out.ravel()

        sol = solve_ivp(rhs, (t0, t1), rho.ravel(), method="DOP853", rtol=1e-9, atol=1e-11)
        return sol.y[:, -1].reshape(dim, dim)

    def dressing(t):
        """Unitary S whose columns are the states DRESSED by the far exchange transitions at the current flux
        (exact diagonalisation, each eigenvector assigned to the bare state it overlaps most, phase fixed),
        written in the qubit frames at time t. The engine's basis is the dressed one for far couplings (states
        follow the dressing adiabatically), the bare one for near couplings."""
        lvl = np.indices((lv,) * n).reshape(n, -1)
        energy = np.zeros(dim)
        for q, qp in enumerate(p.qubits):
            f = qp.frequency_ghz(flux[q])
            energy += TWO_PI * (f * lvl[q] + qp.alpha_ghz / 2 * lvl[q] * (lvl[q] - 1))
        for (i, j), c in chi.items():
            energy += c * lvl[i] * lvl[j]  # ZZ / blockade: they move the levels too
        h = np.diag(energy).astype(complex)
        diff = np.abs(energy[:, None] - energy[None, :])
        for a, bb, jg in p.exchange:
            v = TWO_PI * jg * (b[a].conj().T @ b[bb])  # a gains, b loses: rows (x_a+1, x_b−1)
            for xa in range(lv - 1):
                for xb in range(1, lv):
                    # all matrix elements of this pair transition (any state of the other qubits)
                    rows = (lvl[a] == xa + 1) & (lvl[bb] == xb - 1)
                    cols = (lvl[a] == xa) & (lvl[bb] == xb)
                    # same rule as the engine: near if near for ANY state of the others in |0> or |1> (a
                    # spectator in |2> exists only after leakage and never makes a transition near)
                    others_ok = np.all([lvl[q] < 2 for q in range(n) if q not in (a, bb)], axis=0)
                    sel = np.outer(rows & others_ok, cols & others_ok) & (np.abs(v) > 0)
                    if not np.any(diff[sel] < p.exchange_cut * TWO_PI * jg):
                        sel = np.outer(rows, cols) & (np.abs(v) > 0)
                        h += np.where(sel, v, 0) + np.where(sel, v, 0).conj().T
        _, vec = np.linalg.eigh(h)
        order = np.argmax(np.abs(vec) ** 2, axis=0)
        s_lab = np.zeros((dim, dim), complex)
        for col, bare in enumerate(order):
            ph = vec[bare, col] / abs(vec[bare, col])
            s_lab[:, bare] = vec[:, col] / ph
        frame = np.exp(1j * sum(wref[q] * lvl[q] for q in range(n)) * t)  # lab → qubit frames
        return frame[:, None] * s_lab * frame.conj()[None, :]

    t = 0.0
    for op in ops:
        if op["op"] == "set_flux":
            s_old = dressing(t)
            flux[op["qubit"]] = op["flux"]
            s_new = dressing(t)
            m = s_new @ s_old.conj().T  # adiabatic for the far couplings: follow the dressed basis
            rho = m @ rho @ m.conj().T
        elif op["op"] == "idle":
            rho = evolve(rho, t, t + op["duration_ns"])
            t += op["duration_ns"]
        elif op["op"] == "cz":
            a, bb = op["qubits"]
            T = op.get("duration_ns") or p.nominal_cz_ns
            rho = evolve(rho, t, t + T / 2)
            if p.is_coupled(a, bb):
                ph = np.diag(np.exp(1j * math.pi * T / p.nominal_cz_ns * np.diag(num[a] @ num[bb]).real
                                    * (np.diag(num[a]).real == 1) * (np.diag(num[bb]).real == 1)))  # fmt: skip
                # the CZ acts on the computational states: the DRESSED ones (as in the engine)
                sd = dressing(t + T / 2)
                ph = sd @ ph @ sd.conj().T
                rho = ph @ rho @ ph.conj().T
            rho = evolve(rho, t + T / 2, t + T)
            t += T
        else:  # pulse
            k, T = op["qubit"], op["duration_ns"]
            qp = p.qubits[k]
            amp = TWO_PI * qp.drive_ghz_per_au * op["amplitude"]
            drag = op.get("drag", 0.0)

            def e_fn(tau, T=T, amp=amp, drag=drag):
                g, gd = _envelope(np.array([tau]), T)
                return amp * (g[0] + 1j * drag * gd[0])

            delta = TWO_PI * (op["frequency_ghz"] - qp.f_max_ghz)
            rho = evolve(rho, t, t + T, (k, e_fn, delta, op.get("phase_rad", 0.0)))
            t += T
    s_end = dressing(t)
    return s_end.conj().T @ rho @ s_end  # express the result in the dressed basis, like the engine


def trace_distance(a, b):
    return 0.5 * np.abs(np.linalg.eigvalsh(a - b)).sum()


# ------------------------------------------------------------------ couplings.py


def test_far_exchange_gives_the_textbook_zz():
    near, _, s_a, _, zeta, _ = split_exchange(5.118, 4.967, -0.214, -0.221, 0.002, 20, 3)
    assert not near.any()
    # split_exchange is exact (diagonalisation); the textbook formulas are 2nd order: agree to ~(J/Δ)²·few
    assert zeta / TWO_PI == pytest.approx(zz_formula(5.118, 4.967, -0.214, -0.221, 0.002), rel=5e-3)
    assert s_a / TWO_PI == pytest.approx(0.002**2 / (5.118 - 4.967), rel=5e-3)


def test_dispersive_zz_matches_exact_diagonalisation():
    """ζ vs the exact eigenvalues of the 9×9 pair Hamiltonian with full J (all transitions far here, so
    split_exchange diagonalises the same matrix)."""
    fa, fb, aa, ab, j = 5.118, 4.967, -0.214, -0.221, 0.003
    lv = np.arange(3)
    ea = fa * lv + aa / 2 * lv * (lv - 1)
    eb = fb * lv + ab / 2 * lv * (lv - 1)
    h = np.diag((ea[:, None] + eb[None, :]).ravel()).astype(complex)
    bop = np.diag(np.sqrt([1.0, 2.0]), 1)
    v = j * np.kron(bop.T, bop)
    h += v + v.T
    w, vec = np.linalg.eigh(h)
    dressed = {s: w[np.argmax(np.abs(vec[s]) ** 2)] for s in (0, 1, 3, 4)}  # |00>,|01>,|10>,|11>
    zeta_exact = dressed[4] - dressed[3] - dressed[1] + dressed[0]
    _, _, _, _, zeta, _ = split_exchange(fa, fb, aa, ab, j, 20, 3)
    assert zeta / TWO_PI == pytest.approx(zeta_exact, rel=1e-9)


# ------------------------------------------------------------------ engine vs brute force

CASES = {
    "swap_at_resonance": lambda p: [
        pulse(0, pi_amp(p, 0), p.qubits[0].f_max_ghz),
        {"op": "set_flux", "qubit": 0, "flux": flux_for(p, 0, p.qubits[1].f_max_ghz)},
        {"op": "idle", "duration_ns": 150.0},
    ],
    "near_resonance_detuned": lambda p: [
        pulse(0, pi_amp(p, 0), p.qubits[0].f_max_ghz),
        {"op": "set_flux", "qubit": 0, "flux": flux_for(p, 0, p.qubits[1].f_max_ghz + 0.004)},
        {"op": "idle", "duration_ns": 237.0},
    ],
    "pulse_while_resonant": lambda p: [
        {"op": "set_flux", "qubit": 0, "flux": flux_for(p, 0, p.qubits[1].f_max_ghz)},
        pulse(1, pi_amp(p, 1), p.qubits[1].f_max_ghz),
        {"op": "idle", "duration_ns": 60.0},
    ],
    "cz_point_11_20": lambda p: [
        pulse(0, pi_amp(p, 0) / 2, p.qubits[0].f_max_ghz, phase=math.pi / 2),
        pulse(1, pi_amp(p, 1), p.qubits[1].f_max_ghz),
        {
            "op": "set_flux",
            "qubit": 0,
            "flux": flux_for(p, 0, p.qubits[1].f_max_ghz + p.qubits[1].alpha_ghz),
        },
        {"op": "idle", "duration_ns": 120.0},
        {"op": "set_flux", "qubit": 0, "flux": 0.0},
    ],
    "far_ramsey_long": lambda p: [
        pulse(0, pi_amp(p, 0) / 2, p.qubits[0].f_max_ghz),
        pulse(1, pi_amp(p, 1), p.qubits[1].f_max_ghz),
        {"op": "idle", "duration_ns": 1500.0},
        pulse(0, pi_amp(p, 0) / 2, p.qubits[0].f_max_ghz),
    ],
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_exchange_matches_brute_force(case):
    p = chip(2, j=0.004, t1=20.0, t2=15.0)
    ops = CASES[case](p)
    assert trace_distance(simulate_density_matrix(p, ops), brute_force(p, ops)) < 3e-3


def test_blockade_with_relaxation_matches_brute_force():
    """Big χ + T1 during pulses: the case that needs decoherence interleaved inside the pulse."""
    p = chip(2, blockade=[(0, 1, 0.06)], t1=5.0, t2=4.0)
    ops = [
        pulse(0, pi_amp(p, 0), p.qubits[0].f_max_ghz),
        pulse(1, pi_amp(p, 1, 16) * 1.0, p.qubits[1].f_max_ghz + 0.03, T=16.0),
        {"op": "idle", "duration_ns": 300.0},
        pulse(1, pi_amp(p, 1) / 2, p.qubits[1].f_max_ghz + 0.06),
    ]
    assert trace_distance(simulate_density_matrix(p, ops), brute_force(p, ops)) < 3e-3


@pytest.mark.parametrize("chi", [0.0, 0.03])
def test_three_qubits_exchange_and_blockade_match_brute_force(chi):
    """A 3-qubit chain with exchange on both pairs (+ a blockade on the outer pair), near resonance and CZ.

    What is left (~2–3e-3) is the engine's pairwise treatment: effects THROUGH two couplings (~J²/Δ, and the
    spectator dependence of the dressing, ~J·χ/Δ²) are neglected (couplings.py). They grow at a
    next-nearest-neighbour collision: with χ = 0.05 the parked |101> sits 6 MHz from |002> and the difference
    is ~1e-2 (populations ~1e-4, invisible in IQ data), so the test avoids that coincidence."""
    p = chip(3, j=0.004, blockade=[(0, 2, chi)] if chi else [], t1=30.0, t2=25.0)
    f1 = p.qubits[1].f_max_ghz
    ops = [
        pulse(2, pi_amp(p, 2), p.qubits[2].f_max_ghz),
        pulse(
            0, pi_amp(p, 0), p.qubits[0].f_max_ghz + chi
        ),  # blockaded: needs the shifted frequency
        {"op": "set_flux", "qubit": 0, "flux": flux_for(p, 0, f1 + 0.002)},
        {"op": "idle", "duration_ns": 90.0},
        {"op": "cz", "qubits": [1, 2], "duration_ns": 100.0},
        {"op": "set_flux", "qubit": 0, "flux": 0.0},
        pulse(1, pi_amp(p, 1) / 2, f1),
    ]
    assert trace_distance(simulate_density_matrix(p, ops), brute_force(p, ops)) < 4e-3


# ------------------------------------------------------------------ signatures


def pops(p, ops, q):
    """Populations of qubit q after the circuit."""
    rho = run_operations(p, ops).rho
    n, lv = p.n_qubits, p.n_levels
    r = np.moveaxis(rho.reshape((lv,) * (2 * n)), (q, n + q), (0, 1))
    r = r.reshape(lv, lv, lv ** (n - 1), lv ** (n - 1))
    return np.real(np.einsum("aaii->a", r))


def test_blockade_makes_the_second_pulse_miss_and_the_shifted_one_hit():
    p = chip(3, blockade=[(0, 1, 0.06)])
    f = [q.f_max_ghz for q in p.qubits]
    excite0 = pulse(0, pi_amp(p, 0), f[0])
    # blockade pair: q1 does not flip at its normal frequency once q0 is excited ...
    assert pops(p, [excite0, pulse(1, pi_amp(p, 1), f[1])], 1)[1] < 0.03
    # ... but does at f + χ
    assert pops(p, [excite0, pulse(1, pi_amp(p, 1), f[1] + 0.06)], 1)[1] > 0.97
    # a non-blockade qubit is unaffected
    assert pops(p, [excite0, pulse(2, pi_amp(p, 2), f[2])], 2)[1] > 0.99
    # without the neighbour excited, q1 works normally
    assert pops(p, [pulse(1, pi_amp(p, 1), f[1])], 1)[1] > 0.99


def test_swap_follows_the_two_level_formula():
    """At resonance (no decoherence): P(excitation moved) = sin²(J t) (Notes §7.1, case 1)."""
    p = chip(2, j=0.004)
    ops0 = CASES["swap_at_resonance"](p)[:2]
    j = TWO_PI * 0.004
    for t in (20.0, 62.5, 100.0):
        got = pops(p, [*ops0, {"op": "idle", "duration_ns": t}], 1)[1]
        assert got == pytest.approx(math.sin(j * t) ** 2, abs=0.02)


def test_avoided_crossing_in_spectroscopy():
    """With the partner tuned into resonance, a weak long pulse finds TWO lines at f ± J (gap 2J)."""
    p = chip(2, j=0.01)
    f1 = p.qubits[1].f_max_ghz
    tune = {"op": "set_flux", "qubit": 0, "flux": flux_for(p, 0, f1)}
    freqs = f1 + np.linspace(-0.02, 0.02, 41)
    amp = pi_amp(p, 1, 300.0)
    resp = []
    for f in freqs:
        rho = run_operations(p, [tune, pulse(1, amp, f, T=300.0)]).rho
        resp.append(1 - rho[0, 0].real)  # anything excited
    resp = np.array(resp)
    peaks = [
        freqs[i]
        for i in range(1, 40)
        if resp[i] > resp[i - 1] and resp[i] >= resp[i + 1] and resp[i] > 0.3
    ]
    assert len(peaks) == 2
    assert peaks[0] == pytest.approx(f1 - 0.01, abs=0.002) and peaks[1] == pytest.approx(
        f1 + 0.01, abs=0.002
    )
    assert resp[20] < 0.2  # nothing at the bare frequency


def test_cz_point_gives_a_conditional_pi_phase():
    """Parked at Δ = −α_a for t = π/(√2 J): |11> → −|11>, the other states only get single-qubit phases."""
    p = chip(2, j=0.004)
    f1 = p.qubits[1].f_max_ghz
    park = flux_for(p, 0, f1 + p.qubits[1].alpha_ghz)  # |11> meets |02>
    t = math.pi / (math.sqrt(2) * TWO_PI * 0.004)
    for x0 in (0, 1):
        for x1 in (0, 1):
            ops = []
            if x0:
                ops.append(pulse(0, pi_amp(p, 0), p.qubits[0].f_max_ghz))
            if x1:
                ops.append(pulse(1, pi_amp(p, 1), f1))
            st = run_operations(p, ops)
            st.apply({"op": "set_flux", "qubit": 0, "flux": park})
            st.apply({"op": "idle", "duration_ns": t})
            idx = x0 * 3 + x1
            assert st.rho[idx, idx].real > 0.97  # back in the same state, no leakage left in |20>

    # conditional phase from a superposition: (|0>+|1>)|1> on qubit 0 → relative phase shifts by π vs control |0>
    def rel_phase(x1):
        ops = [pulse(0, pi_amp(p, 0) / 2, p.qubits[0].f_max_ghz, phase=math.pi / 2)]
        if x1:
            ops.append(pulse(1, pi_amp(p, 1), f1))
        st = run_operations(p, ops)
        before = np.angle(st.rho[3 + x1, x1])
        st.apply({"op": "set_flux", "qubit": 0, "flux": park})
        st.apply({"op": "idle", "duration_ns": t})
        return np.angle(st.rho[3 + x1, x1]) - before

    diff = (rel_phase(1) - rel_phase(0)) % (2 * math.pi)
    assert diff == pytest.approx(math.pi, abs=0.15)


def test_far_exchange_zz_shows_in_a_ramsey():
    """Far from resonance only the dispersive ZZ remains: a Ramsey on q0 rotates at ζ when q1 is excited."""
    p = chip(2, j=0.004)
    zeta = zz_formula(
        p.qubits[0].f_max_ghz,
        p.qubits[1].f_max_ghz,
        p.qubits[0].alpha_ghz,
        p.qubits[1].alpha_ghz,
        0.004,
    )
    t = 0.25 / abs(zeta)  # a quarter period of the ZZ
    f0 = p.qubits[0].f_max_ghz

    def ramsey(x1):
        ops = [pulse(1, pi_amp(p, 1), p.qubits[1].f_max_ghz)] if x1 else []
        ops += [pulse(0, pi_amp(p, 0) / 2, f0), {"op": "idle", "duration_ns": t}]
        st = run_operations(p, ops)
        return np.angle(st.rho[3 + x1, x1])

    shift = (ramsey(1) - ramsey(0)) % (2 * math.pi)
    assert min(shift, 2 * math.pi - shift) == pytest.approx(math.pi / 2, abs=0.1)


def test_exchange_must_be_on_a_coupled_pair():
    with pytest.raises(ValueError):
        BaseParams.model_validate(
            {"qubits": chip(2).model_dump()["qubits"], "cz_pairs": [], "exchange": [[0, 1, 0.002]]}
        )


# The dev device's design rules (no near transition at flux 0, blockade misses and hits) are checked for every
# device file in test_devices.py.
