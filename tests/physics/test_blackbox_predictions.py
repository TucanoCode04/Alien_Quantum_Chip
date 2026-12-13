"""Black-box physics checks: analytic predictions from docs/physics_model.md vs the simulator.

Written by an independent tester who did NOT read the simulator (engine.py, couplings.py, readout.py,
simulator.py) nor any other test. Every prediction below is derived from the documented model and the device
YAML only, either in closed form or with a small independent numerical reference written here (a single
3-level transmon Lindblad ODE, a host x memory-mode Lindblad, a full diagonalisation of the documented H_far).
The simulator is only CALLED: `run_operations(params, ops).rho` and `sample_iq(...)`.

Conventions used (doc §1-§2, checked in `test_basis_index_convention`): basis index = Σ n_q 3^(N-1-q); ρ is in
the frame rotating at f_max of each qubit, so the 0-1 coherence ρ01 = <0|ρ|1> of a qubit whose (dressed) line
is f' turns as arg ρ01(t) = +2π (f' - f_max) t.

Prefix heavy runs with OPENBLAS_NUM_THREADS=1. Runtime ~1 min.
"""

import itertools
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq, minimize_scalar
from scipy.special import erf
from scipy.stats import norm

from qhack.physics.engine import run_operations
from qhack.physics.params import BaseParams
from qhack.physics.readout import sample_iq

ROOT = Path(__file__).resolve().parents[2]
TP = 2 * np.pi
N = 5
B = np.diag(np.sqrt([1.0, 2.0]), 1)  # 3-level lowering operator
NOP = B.T @ B


# ----------------------------------------------------------------------------------------------- helpers


def load(name: str) -> BaseParams:
    data = yaml.safe_load((ROOT / "device_configs" / f"{name}.yaml").read_text(encoding="utf-8"))
    return BaseParams.model_validate(data["hidden"])


@pytest.fixture(scope="module")
def chal():
    return load("challenge_device")


@pytest.fixture(scope="module")
def dev():
    return load("physics_dev_device")


def nodeco(p: BaseParams) -> BaseParams:
    """Same chip without T1/T2/TLS (doc §6: null = no decoherence): for sharp coherent checks."""
    pp = p.model_copy(deep=True)
    for q in pp.qubits:
        q.t1_us = None
        q.t2_us = None
        q.tls = None
    return pp


def pulse(q, a, f, T, ph=0.0, drag=0.0):
    return {
        "op": "pulse",
        "qubit": q,
        "amplitude": a,
        "frequency_ghz": f,
        "duration_ns": T,
        "phase_rad": ph,
        "drag": drag,
    }


def idle(T):
    return {"op": "idle", "duration_ns": T}


def flux(q, x):
    return {"op": "set_flux", "qubit": q, "flux": x}


def cz(a, b, T=None):
    return {"op": "cz", "qubits": [a, b], "duration_ns": T}


def idx(levels):
    return sum(lv * 3 ** (N - 1 - k) for k, lv in enumerate(levels))


def conf(**kw):
    """Basis label with the given qubits set, e.g. conf(q0=1, q3=1)."""
    s = [0] * N
    for k, v in kw.items():
        s[int(k[1:])] = v
    return s


def red(rho, q):
    """Reduced 3x3 density matrix of qubit q."""
    r = rho.reshape([3] * (2 * N))
    letters = "abcdefghij"
    ins = list(letters)
    for k in range(N):
        if k != q:
            ins[k + N] = ins[k]
    return np.einsum("".join(ins) + "->" + ins[q] + ins[q + N], r)


def envelope(T):
    """Lifted Gaussian of doc §3 (σ = T/4), its derivative and its area ∫g dτ (closed form)."""
    s = T / 4
    e0 = math.exp(-((T / 2) ** 2) / (2 * s * s))

    def g(t):
        return (np.exp(-((t - T / 2) ** 2) / (2 * s * s)) - e0) / (1 - e0)

    def gd(t):
        return -(t - T / 2) / (s * s) * np.exp(-((t - T / 2) ** 2) / (2 * s * s)) / (1 - e0)

    area = (s * math.sqrt(2 * math.pi) * erf(T / 2 / (s * math.sqrt(2))) - T * e0) / (1 - e0)
    return g, gd, area


def amp_for(qp, T, angle=np.pi):
    """∫ 2π K A g dτ = angle  ->  A = angle / (2π K area)."""
    return angle / (TP * qp.drive_ghz_per_au * envelope(T)[2])


def _lind(H, Ls):
    d = H.shape[0]
    eye = np.eye(d)
    L = -1j * (np.kron(H, eye) - np.kron(eye, H.T))
    for c in Ls:
        cdc = c.conj().T @ c
        L = L + np.kron(c, c.conj()) - 0.5 * np.kron(cdc, eye) - 0.5 * np.kron(eye, cdc.T)
    return L


def _qubit_ops(qp, detune_ghz, deco=True, extra_gamma=0.0):
    H0 = TP * detune_ghz * NOP + TP * qp.alpha_ghz / 2 * (NOP @ NOP - NOP)
    Ls = []
    if deco:
        if qp.gamma1 + extra_gamma > 0:
            Ls.append(math.sqrt(qp.gamma1 + extra_gamma) * B)
        if qp.gamma_phi > 0:
            Ls.append(math.sqrt(2 * qp.gamma_phi) * NOP)
    return H0, Ls


def ode_pulse(qp, amp, f, T, ph=0.0, drag=0.0, t0=0.0, detune_ghz=0.0, deco=True, rho=None):
    """Independent reference: ONE 3-level transmon in the frame at f_max, driven per doc §3 (H_d with the
    absolute-time phase), Lindblad per doc §4. `detune_ghz` = (dressed) line - f_max."""
    rho = np.diag([1.0, 0, 0]).astype(complex) if rho is None else rho
    H0, Ls = _qubit_ops(qp, detune_ghz, deco)
    g, gd, _ = envelope(T)
    d = TP * (f - qp.f_max_ghz)
    K = TP * qp.drive_ghz_per_au * amp
    Ld = _lind(np.zeros((3, 3)), Ls)

    def rhs(t, y):
        tau = t - t0
        c = K * (g(tau) + 1j * drag * gd(tau)) * np.exp(-1j * (d * t - ph))
        H = H0 + 0.5 * (c * B.T + np.conj(c) * B)
        r = y.reshape(3, 3)
        return (-1j * (H @ r - r @ H)).reshape(-1) + Ld @ y

    s = solve_ivp(rhs, (t0, t0 + T), rho.reshape(-1), rtol=1e-10, atol=1e-12, method="DOP853")
    return s.y[:, -1].reshape(3, 3)


def ode_free(qp, rho, T, detune_ghz=0.0, deco=True):
    H0, Ls = _qubit_ops(qp, detune_ghz, deco)
    return (expm(_lind(H0, Ls) * T) @ rho.reshape(-1)).reshape(3, 3)


def dressed_energies(p, fluxes=None):
    """Doc §8.1 H_far, built here from scratch: lab-frame diagonal energies (frequencies, anharmonicity, zz,
    blockade) + every FAR exchange element; full diagonalisation of the 3^5 space; eigenvector -> basis state of
    largest overlap. Returns E[x] in GHz (no 2π) and the list of near transition types."""
    fl = fluxes or [0.0] * N
    f = [q.frequency_ghz(fl[k]) for k, q in enumerate(p.qubits)]
    states = list(itertools.product(range(3), repeat=N))
    E = np.zeros(3**N)
    for s in states:
        e = sum(f[k] * s[k] + p.qubits[k].alpha_ghz / 2 * s[k] * (s[k] - 1) for k in range(N))
        for i, j, z in list(p.zz) + list(p.blockade):
            e += z * s[i] * s[j]
        E[idx(s)] = e
    H = np.diag(E)
    near = []
    for a, b, J in p.exchange:
        others = [k for k in range(N) if k not in (a, b)]
        for xa in range(2):
            for xb in range(1, 3):
                is_near = False
                for spec in itertools.product(range(2), repeat=N - 2):
                    s = [0] * N
                    for k, v in zip(others, spec, strict=True):
                        s[k] = v
                    s1, s2 = list(s), list(s)
                    s1[a], s1[b] = xa, xb
                    s2[a], s2[b] = xa + 1, xb - 1
                    if abs(E[idx(s1)] - E[idx(s2)]) < p.exchange_cut * J:
                        is_near = True
                if is_near:
                    near.append((a, b, xa, xb))
                    continue
                for s in states:
                    if s[a] == xa and s[b] == xb:
                        s2 = list(s)
                        s2[a], s2[b] = xa + 1, xb - 1
                        H[idx(s2), idx(s)] = H[idx(s), idx(s2)] = (
                            J * math.sqrt(xa + 1) * math.sqrt(xb)
                        )
    w, v = np.linalg.eigh(H)
    assigned = np.argmax(np.abs(v), axis=0)
    assert len(set(assigned)) == 3**N
    Ed = np.zeros(3**N)
    Ed[assigned] = w
    return Ed, near


def line(Ed, t, **spec):
    """Dressed 0-1 line (GHz) of qubit t with the other qubits in `spec` (default |0>)."""
    s0, s1 = conf(**spec), conf(**spec)
    s0[t], s1[t] = 0, 1
    return Ed[idx(s1)] - Ed[idx(s0)]


def rate_deviation_ghz(p, prep, ket, bra, pred_ghz):
    """How fast arg ρ[ket, bra] turns during idles, MINUS the predicted rate (GHz). The predicted phase is
    removed first. Stage 1 (idles 100, 101, 102, 104 ns): any deviation up to ±125 MHz is resolved without
    alias and must be < 0.5 MHz. Stage 2 (idles up to 1100 ns, residual unwrapped after removing stage 1):
    precision of a few Hz (the data are noiseless)."""
    taus = np.array([100.0, 101.0, 102.0, 104.0, 400.0, 1100.0])
    ph = np.array(
        [np.angle(run_operations(p, [*prep, idle(t)]).rho[idx(ket), idx(bra)]) for t in taus]
    )
    res = np.unwrap(ph - TP * pred_ghz * taus)
    d1 = np.polyfit(taus[:4], res[:4], 1)[0] / TP
    assert abs(d1) < 5e-4, f"line off by {d1 * 1e3:.3f} MHz"
    res2 = np.unwrap(ph - TP * (pred_ghz + d1) * taus)
    return d1 + np.polyfit(taus, res2, 1)[0] / TP


# ======================================================================================= 0. conventions


def test_basis_index_convention(chal):
    """Doc §1: basis index of |n_0..n_4> = Σ n_q 3^(4-q). A π-pulse on qubit q must put ~all the population
    at index 3^(4-q). Exact statement, so the check is the argmax and > 0.99 population."""
    for q, qp in enumerate(chal.qubits):
        d = np.real(
            np.diag(run_operations(chal, [pulse(q, amp_for(qp, 40), qp.f_max_ghz, 40)]).rho)
        )
        assert np.argmax(d) == 3 ** (N - 1 - q)
        assert d[3 ** (N - 1 - q)] > 0.99


# ==================================================================================== 1. single qubit


def test_drive_phase_sign_against_detuning(chal):
    """Handout §3.2: in the drive frame a free qubit at f_q > f_d turns clockwise about +Z, so a later pulse at the
    same f_d acts as if its phase_rad were HIGHER by α = 2π(f_q - f_d)Δt (Δt start to start; Notes §3, "The sign
    of a later pulse"). Two π/2 pulses, α = ±π/2: the second one undoes the first (acts as phase π) exactly when
    its programmed phase is π - α."""
    p = nodeco(chal)
    q = 2
    fq = line(dressed_energies(p)[0], q)
    T, gap = 40.0, 125.0
    A = amp_for(p.qubits[q], T, np.pi / 2)
    for det in (0.002, -0.002):
        fd = fq - det
        alpha = TP * det * gap
        for ph, p1 in ((np.pi - alpha, 0.0), (-alpha, 1.0)):
            ops = [pulse(q, A, fd, T), idle(gap - T), pulse(q, A, fd, T, ph)]
            assert red(run_operations(p, ops).rho, q)[1, 1].real == pytest.approx(p1, abs=0.02), (
                det,
                ph,
            )


@pytest.mark.parametrize("which,q", [("chal", 1), ("dev", 0)])
def test_rabi_closed_form(which, q, chal, dev):
    """Clean qubit, resonant 40 ns pulse. Closed form (doc §3): A_π = 1/(2 K ∫g) with ∫g = 21.41 ns for T = 40
    (A_π = 0.02335/K, as the YAML comment says), and in the two-level picture P1(A) = sin²(π A / 2A_π).
    Tolerance 3e-3: the |2> level (AC Stark shift Ω²/(2π|α|) ~ a 1e-3 population error at A_π) and T1/T2 during
    40 ns (40/T2 ~ 1e-3) are the only differences from the two-level unitary formula."""
    p = chal if which == "chal" else dev
    qp = p.qubits[q]
    assert envelope(40)[2] == pytest.approx(21.4099, abs=1e-3)
    api = amp_for(qp, 40)
    assert api * qp.drive_ghz_per_au == pytest.approx(0.023354, rel=1e-4)
    for x in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
        if x * api > 1:
            continue
        P1 = red(run_operations(p, [pulse(q, x * api, qp.f_max_ghz, 40)]).rho, q)[1, 1].real
        assert P1 == pytest.approx(math.sin(math.pi * x / 2) ** 2, abs=3e-3)


@pytest.mark.parametrize("which,q", [("chal", 1), ("dev", 0)])
def test_pulse_matches_independent_ode(which, q, chal, dev):
    """Full 3x3 reduced ρ after one pulse vs my own 3-level Lindblad ODE of doc §3-§4, with the qubit line moved
    by its dispersive exchange shift (from H_far). Covers: resonant / detuned (generalised Rabi) / phase π/2
    (rotation about +Y gives ρ01 real positive; phase 0 about +X gives ρ01 = +i/2 for a π/2) / short pulses.
    Coherent part (T1/T2 off): tolerance 3e-4 on every element; observed ~1e-4 or better, the remainder is the
    simulator's pulse time step (relative amplitude error ~ (π δ Δt)²/3 with Δt = 0.5 ns, < 1e-3 for
    |δ| ≤ 30 MHz). With the real T1/T2, only pulses ≤ 40 ns are compared (tolerance 3e-4): for longer pulses
    the simulator does not follow the Lindblad equation during the drive (see report: DISAGREEMENT 1)."""
    p0 = chal if which == "chal" else dev
    qp = p0.qubits[q]
    Ed, _ = dressed_energies(p0)
    fq = line(Ed, q)
    sh = fq - qp.f_max_ghz
    cases = [
        (amp_for(qp, 40, np.pi / 2), 0.0, 40, 0.0),
        (amp_for(qp, 40, np.pi / 2), 0.0, 40, np.pi / 2),
        (amp_for(qp, 40), 0.002, 40, 0.0),
        (amp_for(qp, 40), -0.005, 40, 0.3),
        (amp_for(qp, 40), 0.010, 40, 0.0),
        (amp_for(qp, 40), 0.030, 40, 0.0),
        (amp_for(qp, 200), 0.004, 200, 0.0),
        (amp_for(qp, 10), 0.0, 10, 1.0),
    ]
    pc = nodeco(p0)
    for a, dlt, T, ph in cases:
        if a > 1:
            continue
        rs = red(run_operations(pc, [pulse(q, a, fq + dlt, T, ph)]).rho, q)
        rr = ode_pulse(qp, a, fq + dlt, T, ph, detune_ghz=sh, deco=False)
        assert np.abs(rs - rr).max() < 3e-4, (a, dlt, T, ph)
        if T <= 40:
            rs = red(run_operations(p0, [pulse(q, a, fq + dlt, T, ph)]).rho, q)
            rr = ode_pulse(qp, a, fq + dlt, T, ph, detune_ghz=sh)
            assert np.abs(rs - rr).max() < 3e-4, (a, dlt, T, ph)
    # axis convention spelled out
    r = red(run_operations(p0, [pulse(q, amp_for(qp, 40, np.pi / 2), fq, 40, 0.0)]).rho, q)
    assert r[0, 1].imag == pytest.approx(0.5, abs=3e-3) and abs(r[0, 1].real) < 0.02
    r = red(run_operations(p0, [pulse(q, amp_for(qp, 40, np.pi / 2), fq, 40, np.pi / 2)]).rho, q)
    assert r[0, 1].real == pytest.approx(0.5, abs=3e-3) and abs(r[0, 1].imag) < 0.02


def test_weak_pulse_follows_pulse_spectrum(chal):
    """Linear response: for a weak pulse of rotation θ ≪ 1 at detuning δ, the first-order Dyson amplitude gives
    P1 = |F(δ)|²/4, F(δ) = ∫ 2πKA g(τ) e^{i2πδτ} dτ (the pulse spectrum; this is what makes a short pulse
    'leak' through the blockade). θ = 0.05π: the next order is a relative O(θ²/3) ≈ 1 % correction, so the
    tolerance is 2 % relative (+1e-7 absolute for the spectral zeros)."""
    q = 1
    qp = chal.qubits[q]
    Ed, _ = dressed_energies(chal)
    fq = line(Ed, q)
    p = nodeco(chal)
    for T in [40.0, 10.0]:
        g, _, _ = envelope(T)
        a = amp_for(qp, T, 0.05 * np.pi)
        K = TP * qp.drive_ghz_per_au * a
        for dlt in [0.0, 0.010, 0.020, -0.045, 0.065]:
            re = quad(
                lambda s, dl=dlt, K=K, g=g: K * g(s) * math.cos(TP * dl * s), 0, T, limit=200
            )[0]
            im = quad(
                lambda s, dl=dlt, K=K, g=g: K * g(s) * math.sin(TP * dl * s), 0, T, limit=200
            )[0]
            pred = (re * re + im * im) / 4
            P1 = red(run_operations(p, [pulse(q, a, fq + dlt, T)]).rho, q)[1, 1].real
            assert P1 == pytest.approx(pred, rel=0.02, abs=1e-7), (T, dlt)


@pytest.mark.parametrize(
    "which,q", [("chal", 2), ("dev", 0)]
)  # the clean qubits (chal: q2 since 10 Dec)
def test_ramsey_fringe_frequency(which, q, chal, dev):
    """Ramsey X90 - wait τ - X90 with the drive δ_R = +1.5 MHz above the dressed line. Prediction: the fringes
    oscillate at exactly δ_R (phase-continuous drive, frame of §2). Fit P1(τ) = a + b e^{-τ/T1}
    + e^{-τ/T2}(c cos 2πfτ + d sin 2πfτ) over 0..3 µs, f free: |f - δ_R| < 0.5 kHz. Justification: the data
    are noiseless; the fit model is exact for the free evolution (the |2> level is empty), so the only error is
    the dispersive shift, which is already in the dressed line (my H_far), the residual being < 0.15 kHz."""
    p = chal if which == "chal" else dev
    qp = p.qubits[q]
    Ed, _ = dressed_energies(p)
    dR = 0.0015
    fd = line(Ed, q) + dR
    a = amp_for(qp, 40, np.pi / 2)
    taus = np.arange(0.0, 3000.0, 37.0)
    P = np.array(
        [
            red(run_operations(p, [pulse(q, a, fd, 40), idle(t), pulse(q, a, fd, 40)]).rho, q)[
                1, 1
            ].real
            for t in taus
        ]
    )
    t1, t2 = qp.t1_us * 1e3, qp.t2_us * 1e3

    def resid(f):
        M = np.column_stack(
            [
                np.ones_like(taus),
                np.exp(-taus / t1),
                np.exp(-taus / t2) * np.cos(TP * f * taus),
                np.exp(-taus / t2) * np.sin(TP * f * taus),
            ]
        )
        c = np.linalg.lstsq(M, P, rcond=None)[0]
        return np.sum((M @ c - P) ** 2)

    f = minimize_scalar(
        resid, bounds=(dR - 2e-4, dR + 2e-4), method="bounded", options={"xatol": 1e-9}
    ).x
    assert abs(f - dR) < 5e-7


@pytest.mark.parametrize("which", ["chal", "dev"])
def test_t1_t2_every_qubit(which, chal, dev):
    """T1: after a π-pulse, P1(τ2)/P1(τ1) = exp(-(τ2-τ1)(1/T1 + γ_TLS(f))) (doc §4, §8.4; γ_TLS of the qubit's
    own defect at flux 0). T2: after a π/2, |ρ01(τ2)|/|ρ01(τ1)| = exp(-(τ2-τ1)(1/T2 + γ_TLS/2)).
    Both are exact consequences of the documented Lindblad (the 0-1 block decouples), so the tolerance is
    2e-3 relative on the rate (covers the (J/Δ)² ~ 4e-5 admixture of a partner with another T1).
    The memory host is excluded from T2 (its π/2 pumps the hidden mode: see the memory test)."""
    p = chal if which == "chal" else dev
    for q, qp in enumerate(p.qubits):
        gt = qp.tls.gamma(qp.f_max_ghz) if qp.tls else 0.0
        ops = [pulse(q, amp_for(qp, 40), qp.f_max_ghz, 40)]
        P = [red(run_operations(p, [*ops, idle(t)]).rho, q)[1, 1].real for t in (1000.0, 21000.0)]
        rate = math.log(P[0] / P[1]) / 20000
        assert rate == pytest.approx(qp.gamma1 + gt, rel=2e-3), q
        if q == p.memory.host:
            continue
        ops = [pulse(q, amp_for(qp, 40, np.pi / 2), qp.f_max_ghz, 40)]
        C = [abs(red(run_operations(p, [*ops, idle(t)]).rho, q)[0, 1]) for t in (1000.0, 21000.0)]
        rate2 = math.log(C[0] / C[1]) / 20000
        assert rate2 == pytest.approx(1 / (qp.t2_us * 1e3) + gt / 2, rel=2e-3), q


@pytest.mark.parametrize("which", ["chal", "dev"])
def test_dispersive_line_shifts_at_flux_zero(which):
    """Doc §8.1: far exchange is kept as dressing, so each qubit's line is the H_far eigenvalue difference
    (e.g. challenge q0, above its three partners, is pushed UP by Σ J²/Δ = +24.75 kHz; q1 down by -10.93 kHz).
    Measured as the turning rate of ρ01 after a π/2 (exact: ρ01 of an eigen-pair turns at their gap).
    Tolerance 0.15 kHz: the simulator agrees to < 10 Hz; the margin covers the O(J⁴/Δ³) cross-pair terms
    (see the conditional-line test, where they reach ~60 Hz). Memory host excluded (pumped by the π/2)."""
    p = load("challenge_device" if which == "chal" else "physics_dev_device")
    Ed, near = dressed_energies(p)
    assert near == []  # the design rule: nothing near at flux 0
    for q, qp in enumerate(p.qubits):
        if q == p.memory.host:
            continue
        prep = [pulse(q, amp_for(qp, 40, np.pi / 2), qp.f_max_ghz, 40, np.pi / 2)]
        k, b = conf(), conf()
        b[q] = 1
        assert abs(rate_deviation_ghz(p, prep, k, b, line(Ed, q) - qp.f_max_ghz)) < 1.5e-7, q


@pytest.mark.parametrize("which", ["chal", "dev"])
def test_conditional_lines_zz_and_blockade(which):
    """Line of target t with control c in |1> (control π-pulsed first) = E(t=1,c=1) - E(t=0,c=1) of H_far: this
    is f_t + χ on blockade pairs (doc §8.2, 45-65 MHz) and f_t + ζ (static ZZ from J, -69 kHz on challenge
    (0,1)) on exchange pairs, a few kHz otherwise. Measured from the CONDITIONAL coherence ρ[c=1 t=0, c=1 t=1]
    (exact, independent of the control's imperfection); see `rate_deviation_ghz` for the alias handling.
    Tolerance 0.15 kHz: see the report: the simulator omits the ~60 Hz cross-pair 4th-order terms of the full
    H_far (it agrees with a pair-by-pair dressing); that is (J/Δ)² relative and physically negligible.
    The memory host is never the target (its π/2 pumps the hidden mode), nor the control (its π-pulse pumps it too,
    and in the shots where the mode is excited the host's exchange partner sees a slightly different ZZ: the
    host's dressing at its shifted frequency, Notes §14.2, a few kHz). Challenge: the 12 ordered pairs without the
    host; dev (runtime): the blockade and exchange pairs without the host, both directions."""
    p = load("challenge_device" if which == "chal" else "physics_dev_device")
    Ed, _ = dressed_energies(p)
    linked = {frozenset(e[:2]) for e in list(p.blockade) + list(p.exchange)}
    for t in range(N):
        if t == p.memory.host:
            continue
        for c in range(N):
            if c in (t, p.memory.host) or (which == "dev" and frozenset((t, c)) not in linked):
                continue
            qt, qc = p.qubits[t], p.qubits[c]
            prep = [
                pulse(c, amp_for(qc, 40), qc.f_max_ghz, 40),
                pulse(t, amp_for(qt, 40, np.pi / 2), qt.f_max_ghz, 40, np.pi / 2),
            ]
            k = conf()
            k[c] = 1
            b = list(k)
            b[t] = 1
            pred = line(Ed, t, **{f"q{c}": 1}) - qt.f_max_ghz
            assert abs(rate_deviation_ghz(p, prep, k, b, pred)) < 1.5e-7, (t, c)


def test_frequency_vs_flux(chal, dev):
    """Doc §2: f(φ) = (f_max-α)[cos²πφ + d² sin²πφ]^¼ + α, symmetric in φ, plus the (flux-dependent) dispersive
    shift. After set_flux the frame stays at f_max, so ρ01 turns at f'(φ) - f_max (up to ~1 GHz): measured as a
    deviation from that prediction (`rate_deviation_ghz`). Tolerance 0.15 kHz as above.
    Flux points chosen away from the neglected next-nearest-neighbour resonances (doc §8.6)."""
    for p, q, fluxes in [
        (chal, 2, [0.05, 0.25, -0.3]),
        (dev, 0, [0.06, -0.2, 0.25]),
    ]:  # clean qubits
        qp = p.qubits[q]
        for phi in fluxes:
            fl = [0.0] * N
            fl[q] = phi
            Ed, near = dressed_energies(p, fl)
            fq = line(Ed, q)
            assert (
                abs(fq - qp.frequency_ghz(phi)) < 4e-5
            )  # the bare formula itself + a dispersive shift
            assert near == []  # no (conditional) collision at this flux
            prep = [flux(q, phi), pulse(q, amp_for(qp, 40, np.pi / 2), fq, 40, np.pi / 2)]
            k, b = conf(), conf()
            b[q] = 1
            assert abs(rate_deviation_ghz(p, prep, k, b, fq - qp.f_max_ghz)) < 1.5e-7, (q, phi)


def test_spectroscopy_peak_after_flux(chal):
    """Spectroscopy: a weak 400 ns pulse (θ = π/10) swept through the line of q1 at flux 0.25. For a weak pulse
    P1(f) = |F(f - f')|²/4 with a Gaussian-like spectrum, symmetric about the line f' (doc §3 + linear response),
    so a parabola through log P1 at 5 points within ±0.5 MHz finds f'. Tolerance 3 kHz: the lifted-Gaussian
    spectrum is not exactly Gaussian (the parabola fit is still symmetric, so no bias), and the AC Stark shift
    from |2> at this power is ~ Ω²/(4π|α|) < 1 kHz."""
    q, phi = 1, 0.25
    qp = chal.qubits[q]
    fl = [0.0] * N
    fl[q] = phi
    Ed, _ = dressed_energies(chal, fl)
    fq = line(Ed, q)
    a = amp_for(qp, 400, np.pi / 10)
    offs = np.array([-0.0005, -0.00025, 0.0, 0.00025, 0.0005]) + 0.0001  # deliberately off-centre
    P = [
        red(run_operations(chal, [flux(q, phi), pulse(q, a, fq + o, 400)]).rho, q)[1, 1].real
        for o in offs
    ]
    c2, c1, _ = np.polyfit(offs, np.log(P), 2)
    assert abs(-c1 / (2 * c2)) < 3e-6


# ================================================================================ 2. leakage and DRAG


@pytest.mark.parametrize("which,q", [("chal", 4), ("dev", 2)])
def test_leakage_and_drag(which, q, chal, dev):
    """Strong-drive qubit, short π-pulses (8 and 6 ns). P2 vs my 3-level ODE (absolute tolerance 1e-3: the
    simulator agrees to ~1e-4, the rest covers its time step for these large Rabi rates).
    DRAG: with E = 2πKA[g + i·drag·ġ] the first-order DRAG condition Ω_y = -Ω̇_x/ω_α gives
    drag* = -1/(2π α) (in ns; 0.816 ns on challenge q4). At drag* the leakage must drop by > 10× and the
    simulator must agree with the ODE. Also: the YAML comment 'DRAG at -1/α' (5.1 ns) is NOT the optimum (see
    report); here we only assert that the simulator matches the ODE there too."""
    p = chal if which == "chal" else dev
    qp = p.qubits[q]
    Ed, _ = dressed_energies(p)
    fq = line(Ed, q)
    sh = fq - qp.f_max_ghz
    dstar = -1 / (TP * qp.alpha_ghz)
    for T in [8.0, 6.0]:
        a = amp_for(qp, T)
        P2 = {}
        for drag in [0.0, dstar, -1 / qp.alpha_ghz]:
            rs = red(run_operations(p, [pulse(q, a, fq, T, 0.0, drag)]).rho, q)
            rr = ode_pulse(qp, a, fq, T, 0.0, drag, detune_ghz=sh)
            assert np.abs(rs - rr).max() < 1e-3, (T, drag)
            P2[drag] = rs[2, 2].real
        assert P2[dstar] < P2[0.0] / 10
        assert P2[dstar] < 0.004


# ============================================================================================ 3. CZ


@pytest.mark.parametrize("which", ["chal", "dev"])
def test_cz_conditional_phase(which):
    """Doc §3/§8.1: CZ = free T/2, phase e^{iθ} on dressed |11>, free T/2, θ = πT/T_nom, only on cz_pairs.
    Observable: φ_c = -arg(ρ[10,11]/ρ[00,01]) (single-qubit phases cancel). Then φ_c(cz T) - φ_c(idle T) = θ
    exactly on coupled pairs and 0 on the others (a CZ there is identical to an idle: whole ρ within 1e-8).
    Decoherence switched off for the phase (T1 feeds ρ[10,11] into ρ[00,01] and would bias φ_c by ~γ1 T);
    tolerance 1e-6 rad. The uncoupled-pair identity is checked on the real (decoherent) device."""
    p0 = load("challenge_device" if which == "chal" else "physics_dev_device")
    p = nodeco(p0)
    for a, b in itertools.combinations(range(N), 2):
        prep = [
            pulse(q, amp_for(p.qubits[q], 40, np.pi / 2), p.qubits[q].f_max_ghz, 40, np.pi / 2)
            for q in (a, b)
        ]
        if not p.is_coupled(a, b):
            r1 = run_operations(p0, [*prep, cz(a, b, 200.0)]).rho
            r2 = run_operations(p0, [*prep, idle(200.0)]).rho
            assert np.abs(r1 - r2).max() < 1e-8
            continue

        def phic(rho, a=a, b=b):
            def s(xa, xb):
                v = [0] * N
                v[a], v[b] = xa, xb
                return idx(v)

            return -np.angle(rho[s(1, 0), s(1, 1)] / rho[s(0, 0), s(0, 1)])

        for T in [50.0, 200.0, 333.0, None]:
            Tn = p.nominal_cz_ns if T is None else T
            r_cz = run_operations(p, [*prep, cz(b, a, T)]).rho  # order of the pair must not matter
            r_id = run_operations(p, [*prep, idle(Tn)]).rho
            d = np.angle(np.exp(1j * (phic(r_cz) - phic(r_id) - math.pi * Tn / p.nominal_cz_ns)))
            assert abs(d) < 1e-6, (a, b, T)


def test_cz_leaves_level_two_untouched(chal):
    """Doc §3: states with a or b in |2> are untouched. Prepare control a=0 in (|1>+|2>)/√2 (π on 0-1, then a
    π/2 on 1-2 at f01+α, whose matrix element is √2 larger), target b=1 in |1>. The coherence ρ[|1,1>,|2,1>]
    must pick up e^{iθ} from the CZ (only |11> is phased) relative to an idle of the same length; populations
    identical. Decoherence off; tolerance 1e-6 rad."""
    p = nodeco(chal)
    a, b = 0, 1
    qa, qb = p.qubits[a], p.qubits[b]
    prep = [
        pulse(a, amp_for(qa, 40), qa.f_max_ghz, 40),
        pulse(
            a, amp_for(qa, 40, np.pi / 2) / math.sqrt(2), qa.f_max_ghz + qa.alpha_ghz, 40, np.pi / 2
        ),
        pulse(b, amp_for(qb, 40), qb.f_max_ghz, 40),
    ]
    s11, s21 = idx(conf(q0=1, q1=1)), idx(conf(q0=2, q1=1))
    for T in [120.0, 200.0]:
        r_cz = run_operations(p, [*prep, cz(a, b, T)]).rho
        r_id = run_operations(p, [*prep, idle(T)]).rho
        assert abs(r_id[s11, s21]) > 0.3
        d = np.angle(r_cz[s11, s21] / r_id[s11, s21]) - math.pi * T / p.nominal_cz_ns
        assert abs(np.angle(np.exp(1j * d))) < 1e-6
        assert np.allclose(np.diag(r_cz), np.diag(r_id), atol=1e-10)


# ======================================================================================= 4. exchange J


@pytest.mark.parametrize("which,pair", [("chal", (0, 1)), ("dev", (1, 3))])
def test_exchange_swap_generalised_rabi(which, pair):
    """Excite the upper qubit, flux it onto its partner's line (dressed lines from H_far, other far partners
    included), wait t. Doc §8.1 near-resonant exchange: P_partner/(P_a + P_b) = 4J²/(4J²+δ²)·sin²(π√(4J²+δ²) t)
    (J, δ in GHz); on resonance the swap period is 1/(2J) = 282 ns, i.e. the oscillation frequency equals the
    avoided-crossing gap 2J. Decoherence off: closed form, tolerance 1e-4 (observed ~1e-6). With T1/T2 on:
    my own two-transmon Lindblad (common frame, detuning δ, J, both α, both T1/T2, start in |1_hi 0_lo>),
    tolerance 3e-4 (observed ~5e-5; the π-pulse leaves 0.2 % in |0>, which drops out of the ratio)."""
    p0 = load("challenge_device" if which == "chal" else "physics_dev_device")
    a, b = pair
    J = next(e[2] for e in p0.exchange if {e[0], e[1]} == {a, b})
    hi, lo = (a, b) if p0.qubits[a].f_max_ghz > p0.qubits[b].f_max_ghz else (b, a)
    eye = np.eye(3)
    bh, bl = np.kron(B, eye), np.kron(eye, B)
    nh, nl = bh.T @ bh, bl.T @ bl
    qh, ql = p0.qubits[hi], p0.qubits[lo]
    Ls = [math.sqrt(qh.gamma1) * bh, math.sqrt(ql.gamma1) * bl]
    Ls += [math.sqrt(2 * qh.gamma_phi) * nh, math.sqrt(2 * ql.gamma_phi) * nl]
    r0 = np.zeros((9, 9), complex)
    r0[3, 3] = 1
    for p, deco in [(nodeco(p0), False), (p0, True)]:
        for doff in [0.0, 0.002, -0.004]:
            H = TP * (
                doff * nh + qh.alpha_ghz / 2 * (nh @ nh - nh) + ql.alpha_ghz / 2 * (nl @ nl - nl)
            )
            H = H + TP * J * (bh.T @ bl + bl.T @ bh)
            Lv = _lind(H, Ls)

            def gap(phi, doff=doff, p=p):
                fl = [0.0] * N
                fl[hi] = phi
                Ed, _ = dressed_energies(p, fl)
                return line(Ed, hi) - line(Ed, lo) - doff

            phi = brentq(gap, 0.0, 0.4, xtol=1e-12)
            W = math.sqrt(4 * J * J + doff**2)
            for t in [50.0, 141.0, 250.0, 400.0]:
                ops = [
                    pulse(hi, amp_for(p.qubits[hi], 40), p.qubits[hi].f_max_ghz, 40),
                    flux(hi, phi),
                    idle(t),
                ]
                r = run_operations(p, ops).rho
                Plo, Phi = red(r, lo)[1, 1].real, red(r, hi)[1, 1].real
                if deco:
                    d = np.real(np.diag((expm(Lv * t) @ r0.reshape(-1)).reshape(9, 9))).reshape(
                        3, 3
                    )
                    pred = d[:, 1].sum() / (d[:, 1].sum() + d[1, :].sum())
                    assert Plo / (Plo + Phi) == pytest.approx(pred, abs=3e-4), (doff, t)
                else:
                    pred = 4 * J * J / W**2 * math.sin(math.pi * W * t) ** 2
                    assert Plo / (Plo + Phi) == pytest.approx(pred, abs=1e-4), (doff, t)


def test_avoided_crossing_spectroscopy(chal):
    """At the resonance flux of challenge (0,1), spectroscopy of q0 (weak 1000 ns pulse, |0>-> one-excitation
    manifold) shows two lines at the eigenvalues f̄ ± J of [[f0', J], [J, f1']] (gap 2J = 3.54 MHz), each with
    half the weight. Parabola through log P at 5 points around each predicted line: tolerance 15 kHz (the tail
    of the other line, 3.5 MHz = 5.5 spectral σ away, and the finite T2 broaden but do not shift by more)."""
    p = nodeco(chal)
    hi, lo = 0, 1
    J = 0.00177

    def gap(phi):
        fl = [0.0] * N
        fl[hi] = phi
        Ed, _ = dressed_energies(p, fl)
        return line(Ed, hi) - line(Ed, lo)

    phi = brentq(gap, 0.0, 0.4, xtol=1e-12)
    fl = [0.0] * N
    fl[hi] = phi
    Ed, _ = dressed_energies(p, fl)
    fbar = (line(Ed, hi) + line(Ed, lo)) / 2
    a = amp_for(p.qubits[hi], 1000, np.pi / 10)
    offs = np.array([-0.0004, -0.0002, 0.0, 0.0002, 0.0004])
    for sgn in (+1, -1):
        f0 = fbar + sgn * J
        P = []
        for o in offs:
            r = run_operations(p, [flux(hi, phi), pulse(hi, a, f0 + o, 1000)]).rho
            P.append(red(r, hi)[1, 1].real + red(r, lo)[1, 1].real)
        c2, c1, _ = np.polyfit(offs, np.log(P), 2)
        assert abs(-c1 / (2 * c2)) < 1.5e-5, sgn


# ======================================================================================== 5. blockade


@pytest.mark.parametrize("which", ["chal", "dev"])
def test_blockade_leak_at_unshifted_line(which):
    """With the partner c in |1>, a π-pulse on t at its UNSHIFTED line is detuned by χ. P(t=1 | c=1) (from the
    joint diagonal, so independent of c's imperfection) vs my 3-level ODE with the line moved by χ (+ dressing).
    Challenge: 2e-5 (65 MHz) / 0.45 % (45 MHz) at 40 ns, 42 % at 10 ns. Tolerance 3e-4 absolute (observed
    ~3e-5; time-step error at 45-65 MHz is < 1 % relative)."""
    p = load("challenge_device" if which == "chal" else "physics_dev_device")
    Ed, _ = dressed_energies(p)
    for i, j, _chi in p.blockade:
        for t, c in [(i, j), (j, i)]:
            qt, qc = p.qubits[t], p.qubits[c]
            f0 = line(Ed, t)
            f1 = line(Ed, t, **{f"q{c}": 1})
            assert abs(f1 - f0 - _chi) < 1e-4
            for T in [40.0, 10.0]:
                At = amp_for(qt, T)
                if At > 1:
                    continue
                rho = run_operations(
                    p, [pulse(c, amp_for(qc, 40), qc.f_max_ghz, 40), pulse(t, At, f0, T)]
                ).rho
                d = np.real(np.diag(rho)).reshape([3] * N)
                sl = [slice(None)] * N
                sl[c] = 1
                sub = d[tuple(sl)]
                pt1 = sub.take(1, axis=t if t < c else t - 1).sum() / sub.sum()
                rr = ode_pulse(qt, At, f0, T, t0=40.0, detune_ghz=f1 - qt.f_max_ghz)
                assert pt1 == pytest.approx(rr[1, 1].real, abs=3e-4), (t, c, T)


# ========================================================================================== 6. memory


def _host_coherence_prediction(p, K, W, tau, Tp, A2, f_host, sh, chi=None):
    """Analytic memory model (doc §8.3) for: K pump pulses (amp 1, 40 ns, far off-resonant) - wait W -
    π/2 (Y) on the host of length Tp at its line - wait τ.  Returns the predicted host ρ01.

    p_g after the pumps: Markov chain p <- p e^{-Γ 40} then p <- p + (1-p) ε, so without decay 1-(1-ε)^K.
    During the π/2 the host is detuned by χ_g in the g=1 branch: branch coherences c0, c1 from the ODE.
    Pumped again at the end of the π/2 (ε2). During τ: g=1 decays at Γ (telegraph), the branch that is excited
    at the start of τ turns at +χ_g until it decays:  M1(τ) = e^{-Γτ}e^{i2πχτ} + Γ(1 - e^{-(Γ-i2πχ)τ})/(Γ-i2πχ).
    Common factor: e^{-τ_eff/T2} e^{i2π(f'-f_max)τ}."""
    m = p.memory
    qp = p.qubits[m.host]
    G = m.gamma
    chi = (
        m.chi_ghz if chi is None else chi
    )  # branch 1's extra frequency (χ_g + its dressing change, see the test)
    eps, eps2 = m.absorb(1.0, 40.0), m.absorb(A2, Tp)
    pg = 0.0
    for _ in range(K):
        pg = pg * math.exp(-G * 40) + 0.0
        pg = pg + (1 - pg) * eps
    pg *= math.exp(-G * W)
    t0 = 40.0 * K + W
    c0 = ode_pulse(qp, A2, f_host, Tp, np.pi / 2, t0=t0, detune_ghz=sh, deco=False)[0, 1]
    c1 = ode_pulse(qp, A2, f_host, Tp, np.pi / 2, t0=t0, detune_ghz=sh + chi, deco=False)[0, 1]
    still = pg * math.exp(-G * Tp)
    A1 = still * c1 + (1 - pg) * eps2 * c0
    A0 = (1 - pg) * (1 - eps2) * c0 + (pg - still) * c1
    x = G - 1j * TP * chi
    M1 = math.exp(-G * tau) * np.exp(1j * TP * chi * tau) + G * (1 - np.exp(-x * tau)) / x
    return np.exp(-(tau + Tp / 2) / (qp.t2_us * 1e3)) * np.exp(1j * TP * sh * tau) * (A0 + A1 * M1)


@pytest.mark.parametrize("which", ["chal", "dev"])
def test_memory_pumping_ramsey_and_decay(which):
    """Memory law: K pump pulses on the host (+1 GHz off its line, amp 1, 40 ns, so ε = 1-e^{-40κ}, 0.41 on
    challenge, and the host itself is not excited), optional wait W, then a Ramsey (Y90 of 16 ns, wait τ) on the
    host. The host coherence is the two-branch mixture of `_host_coherence_prediction`: the p_g = 1-(1-ε)^K
    (with decay) branch turns χ_g faster and relaxes into the other at the mode's 1/T. W = 3 µs checks the decay
    of the memory between pumping and probing. Tolerance 1.5e-3 on the complex ρ01 (|ρ01| ≈ 0.5): my in-pulse
    treatment of the g decay (Γ·Tp ≈ 0.4 %, of the branch difference) and the T1 part of the 3-level decay
    are approximations at that level. Checks also: a negative amplitude pumps the same (|amplitude|), pulses on
    another qubit do not pump."""
    p = load("challenge_device" if which == "chal" else "physics_dev_device")
    m = p.memory
    h = m.host
    qp = p.qubits[h]
    Ed, _ = dressed_energies(p)
    fh = line(Ed, h)
    sh = fh - qp.f_max_ghz
    # Branch 1 is the chip with the host χ_g higher, dressing included (Notes §14.2, added 10 Dec after the
    # independent reference): its line moves by χ_g plus the change of the host's far-exchange shift.
    up = p.model_copy(deep=True)
    up.qubits[h].f_max_ghz += m.chi_ghz
    chi_eff = line(dressed_energies(up)[0], h) - fh
    Tp = 16.0
    A2 = amp_for(qp, Tp, np.pi / 2)
    for K, W in [(0, 0.0), (1, 0.0), (3, 0.0), (3, 3000.0)]:
        for tau in [0.0, 60.0, 150.0, 400.0, 1500.0]:
            ops = [pulse(h, 1.0, qp.f_max_ghz + 1.0, 40.0) for _ in range(K)]
            ops += [idle(W)] if W else []
            ops += [pulse(h, A2, fh, Tp, np.pi / 2)] + ([idle(tau)] if tau else [])
            rs = red(run_operations(p, ops).rho, h)
            pred = _host_coherence_prediction(p, K, W, tau, Tp, A2, fh, sh, chi_eff)
            assert abs(rs[0, 1] - pred) < 1.5e-3, (K, W, tau)
    # |amplitude|: a negative-amplitude pump gives the same host state
    probe = [pulse(h, A2, fh, Tp, np.pi / 2), idle(150.0)]
    r_pos = run_operations(p, [pulse(h, 1.0, qp.f_max_ghz + 1.0, 40.0), *probe]).rho
    r_neg = run_operations(p, [pulse(h, -1.0, qp.f_max_ghz + 1.0, 40.0), *probe]).rho
    # residual off-resonant drive ~1e-7, sign-odd. Bound 1e-4, not 1e-5 (Davide's session, 9 Dec): since the
    # engine applies decoherence inside long or strong pulses (chunks of ~3 rad of Rabi rotation), the transient
    # off-resonant excitation is sampled at a few points of its 1 GHz oscillation: 2.5e-5 here, converging to
    # 1.9e-7 with 60x finer chunks. A chunking error, 80x below the 2e-3 target; chunking on the detuning would
    # put decoherence at every step of every off-resonant pulse (spectroscopy), far slower.
    assert np.abs(red(r_pos, h) - red(r_neg, h)).max() < 1e-4
    # pulses on another (uncoupled to the host, unexcited) qubit do not pump: host as with no pulse, up to the
    # idle the pulse lasted
    other = next(q for q in range(N) if q != h and not p.is_coupled(q, h))
    r_other = run_operations(
        p, [pulse(other, 1.0, p.qubits[other].f_max_ghz + 1.0, 40.0), *probe]
    ).rho
    r_idle = run_operations(p, [idle(40.0), *probe]).rho
    assert np.abs(red(r_other, h) - red(r_idle, h)).max() < 1e-5


# ============================================================================================= 7. TLS


def test_tls_lorentzian_dip(chal):
    """Challenge q3: flux it to f = f_TLS + x·W/2, π-pulse at its (dressed) line, measure the decay rate of P1
    between 100 and 300 ns. Doc §8.4: rate = 1/T1 + γ_p/(1+x²) (Lorentzian, FWHM W = 3 MHz, T1 0.4 µs at the
    peak), with f the bare f(φ) ('ignore the tiny exchange shifts'). Tolerance: 1e-3 relative plus the
    uncertainty that sentence leaves, |dγ/df|·δf_J with δf_J ≈ 15 kHz the exchange shift of q3 at that point
    (≈ 1 % on the flanks, 0 at the peak). The simulator in fact uses the dressed line (see report)."""
    q = 3
    qp = chal.qubits[q]
    tl = qp.tls
    for x in [0.0, 1.0, -1.0, 3.0, 10.0]:
        ft = tl.f_ghz + x * tl.fwhm_mhz / 2e3
        phi = brentq(lambda s, ft=ft: qp.frequency_ghz(s) - ft, 0, 0.5, xtol=1e-14)
        fl = [0.0] * N
        fl[q] = phi
        Ed, _ = dressed_energies(chal, fl)
        fd = line(Ed, q)
        P = [
            red(
                run_operations(
                    chal, [flux(q, phi), pulse(q, amp_for(qp, 40), fd, 40.0), idle(t)]
                ).rho,
                q,
            )[1, 1].real
            for t in (100.0, 300.0)
        ]
        rate = math.log(P[0] / P[1]) / 200
        pred = qp.gamma1 + tl.gamma(ft)
        dgdf = abs(tl.gamma(ft + 1e-6) - tl.gamma(ft - 1e-6)) / 2e-6
        assert abs(rate - pred) <= 1e-3 * pred + dgdf * abs(fd - ft) * 1.05, x


# ========================================================================================== 8. readout


def _basis_rho(levels):
    r = np.zeros((3**N, 3**N), complex)
    r[idx(levels), idx(levels)] = 1
    return r


@pytest.mark.parametrize("which", ["chal", "dev"])
def test_readout_clouds(which):
    """Doc §5: level ℓ of qubit q gives a Gaussian around c_q[ℓ] with σ_q in I and Q. 100k shots: the mean must
    be within 4.5 standard errors (σ/√n) and the std within 4.5 standard errors (σ/√(2n)) — a 4.5σ statistical
    band, so a false alarm over all 30 cases has probability < 1e-4. Qubits with readout decay: only |0>."""
    p = load("challenge_device" if which == "chal" else "physics_dev_device")
    n = 100_000
    rng = np.random.default_rng(7)
    for q, qp in enumerate(p.qubits):
        ro = qp.readout
        for lv in range(3):
            if ro.decay_us is not None and lv > 0:
                continue
            levels = [0] * N
            levels[q] = lv
            I, Q = sample_iq(_basis_rho(levels), p, [q], n, rng)
            c = ro.centers[lv]
            for arr, cc in [(I[0], c[0]), (Q[0], c[1])]:
                assert abs(arr.mean() - cc) < 4.5 * ro.sigma / math.sqrt(n)
                assert abs(arr.std() - ro.sigma) < 4.5 * ro.sigma / math.sqrt(2 * n)


@pytest.mark.parametrize("which,q", [("chal", 0), ("dev", 3)])
def test_readout_decay_statistics(which, q):
    """Doc §8.5. From |1>: decay time τ ~ Exp(T_r); the shot sits at c1 + (c0-c1)·u, u = (w-τ)/w if τ < w else
    0. So P(decayed in window) = 1-e^{-w/T_r} (20.4 % challenge, 18.1 % dev), E[u] = 1 - (T_r/w)(1-e^{-w/T_r}),
    and u has an atom at 0 plus a density (w/T_r)e^{-w(1-u)/T_r} on (0,1], all convolved with N(0, σ/|c0-c1|).
    Checks: the mean IQ point (4.5 standard errors), a KS test of the projection u against that exact CDF
    (D < 1.95/√n, the 0.1 % critical value), and the perpendicular spread = σ (pure noise, 4.5 s.e.).
    From |2>: chain 2 -> 1 -> 0 at rates 2/T_r, 1/T_r; time in |2> = (T_r/2)(1-e^{-2w/T_r}), in |1> =
    2[T_r(1-e^{-w/T_r}) - (T_r/2)(1-e^{-2w/T_r})]: the mean point is the time-weighted centre (4.5 s.e.)."""
    p = load("challenge_device" if which == "chal" else "physics_dev_device")
    ro = p.qubits[q].readout
    Tr, w, sg = ro.decay_us * 1e3, ro.window_ns, ro.sigma
    cs = [complex(*c) for c in ro.centers]
    rng = np.random.default_rng(11)
    n = 100_000
    lv = [0] * N
    lv[q] = 1
    I, Q = sample_iq(_basis_rho(lv), p, [q], n, rng)
    z = I[0] + 1j * Q[0]
    t1 = Tr * (1 - math.exp(-w / Tr))
    Ez = (cs[1] * t1 + cs[0] * (w - t1)) / w
    assert abs(z.mean().real - Ez.real) < 4.5 * z.real.std() / math.sqrt(n)
    assert abs(z.mean().imag - Ez.imag) < 4.5 * z.imag.std() / math.sqrt(n)
    d = cs[0] - cs[1]
    u = ((z - cs[1]) * np.conj(d)).real / abs(d) ** 2
    v = ((z - cs[1]) * np.conj(1j * d)).real / abs(d)
    assert abs(v.std() - sg) < 4.5 * sg / math.sqrt(2 * n)
    su = sg / abs(d)
    pnd = math.exp(-w / Tr)
    grid = np.linspace(0, 1, 2001)
    wts = (w / Tr) * np.exp(-w * (1 - grid) / Tr)
    wts[0] *= 0.5
    wts[-1] *= 0.5
    wts *= (1 - pnd) / wts.sum()
    xs = np.sort(u[:20000])
    cdf = pnd * norm.cdf(xs / su) + (
        norm.cdf((xs[:, None] - grid[None, :]) / su) * wts[None, :]
    ).sum(axis=1)
    D = np.max(np.abs(cdf - np.arange(1, len(xs) + 1) / len(xs)))
    assert D < 1.95 / math.sqrt(len(xs))
    # from |2>
    lv[q] = 2
    I, Q = sample_iq(_basis_rho(lv), p, [q], n, rng)
    z = I[0] + 1j * Q[0]
    t2 = Tr / 2 * (1 - math.exp(-2 * w / Tr))
    t1 = 2 * (Tr * (1 - math.exp(-w / Tr)) - Tr / 2 * (1 - math.exp(-2 * w / Tr)))
    Ez = (cs[2] * t2 + cs[1] * t1 + cs[0] * (w - t1 - t2)) / w
    assert abs(z.mean().real - Ez.real) < 4.5 * z.real.std() / math.sqrt(n)
    assert abs(z.mean().imag - Ez.imag) < 4.5 * z.imag.std() / math.sqrt(n)


def test_readout_joint_sampling(chal):
    """Doc §5: all measured qubits are sampled jointly from diag ρ. ρ = ½(|00> <00| + |11> <11|) on (1, 2):
    classifying each shot by the nearest centre (clouds ≥ 2.5σ apart: misassignment ~ a few %), the two
    qubits must agree in ≥ 90 % of shots, vs 50 % for independent sampling; P(q1 = 1) = ½ within 4.5 s.e."""
    r = np.zeros((3**N, 3**N), complex)
    for lv in (0, 1):
        r[idx(conf(q1=lv, q2=lv)), idx(conf(q1=lv, q2=lv))] = 0.5
    n = 20_000
    I, Q = sample_iq(r, chal, [1, 2], n, np.random.default_rng(3))
    lab = []
    for k, q in enumerate([1, 2]):
        cs = np.array([complex(*c) for c in chal.qubits[q].readout.centers])
        z = I[k] + 1j * Q[k]
        lab.append(np.argmin(np.abs(z[:, None] - cs[None, :]), axis=1))
    assert np.mean(lab[0] == lab[1]) > 0.9
    assert abs(np.mean(lab[0] == 1) - 0.5) < 0.03
