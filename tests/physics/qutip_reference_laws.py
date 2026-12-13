"""Independent QuTiP reference of the FULL chip (base §1-7 + exchange, laws and anomalies of §8), tests only.

Built from `docs/physics_model.md` ONLY (plus the operation format of `src/qhack/contracts/experiment.py`
and the two spec formulas `flux_frequency_ghz` / `envelope` reused from `tests/physics/qutip_reference.py`,
which were re-checked against §2-§3). Nothing from `src/qhack/physics/` is read or imported.

What is simulated (full Lindblad equation with `qutip.mesolve`, tight tolerances):
- the qubits (3 levels each, qubit 0 leftmost, per-qubit frames at f_max) and, if `memory` is present, the
  hidden mode g as ONE EXTRA two-level tensor factor appended on the RIGHT (traced out at the end);
- H(t) = H_0 + zz + blockade + 2 pi chi n_host n_g + sum_pairs J (b_a^dag b_b e^{i(w_ref,a - w_ref,b) t} + h.c.)
  + the drive of §3 during pulses; the exchange phases and the drive are time-dependent coefficients;
- collapse operators: T1 and pure dephasing (§4), memory decay sqrt(1/T)|0><1|_g (§8.3), TLS jumps
  sqrt(gamma(f01))|0><1| and sqrt(2 gamma(f01+alpha))|1><2| (§8.4), rebuilt at every flux change;
- the memory pump (Kraus map on g) right after every pulse on the host (§8.3);
- the CZ of §3 as free T/2, instant phase S P S^dag, free T/2 (§8.1);
- the dressed basis S (§8.1): at every set_flux (adiabatic carry S_new S_old^dag) and at the end.

`reference_iq_samples` is an independent Monte-Carlo of the readout decay (§8.5): sampled exponential jump
times of the chain 2 -> 1 -> 0 and the exact time average of the centres over the window.

AMBIGUITIES OF THE SPEC AND THE READING CHOSEN HERE
1. (Most important) §8.1 says E_x is the diagonal energy "in the frame" and that H_far drops the time
   phases. Taken literally this compares PER-QUBIT-FRAME energies: at flux 0 every |..1..0..> <-> |..0..1..>
   pair would then look degenerate ("near", never dressed) whatever the real detuning, and a pair tuned into
   true resonance would look far detuned and be dressed. That contradicts "near-resonant transitions are NOT
   dressed (they swap for real)". Reading used: E_x is the TRUE energy (frame energy + sum_q 2 pi f_ref,q n_q,
   i.e. 2 pi f_q(phi) n_q + anharmonicity + diagonal laws), where the exchange elements are static (time phases
   dropped is then exact). The resulting S_true is carried into the per-qubit frames at the time t where it is
   used: S(t) = D(t)^dag S_true D(t), D(t) = diag(exp(-i sum_q w_ref,q n_q t)); equivalently S(t) diagonalises
   diag(E_true) + far elements WITH their time phase e^{i(w_ref,a - w_ref,b) t}, with the same phase-fixing
   rule. With this, dressed eigenstates are exactly stationary in the returned rho (tested). At t = 0, or when
   all f_ref are equal, this coincides with the literal text. The literal reading is still available for
   comparison: `_simulate(..., literal_dressing=True)` (frame energies, static S, no time phases).
2. With the memory mode, E_x depends on the state of g (+chi n_host when g = 1). S is therefore block
   diagonal in g: S = S_{g=0} (x) |0><0|_g + S_{g=1} (x) |1><1|_g, and the CZ / set_flux / final transforms use
   that block S. The memory pump and decay act on the BARE state (they are physical operations on g); they are
   not re-dressed (the effect is O(J chi / Delta^2), far below the agreement target).
3. "Assign each eigenvector to the basis state it overlaps most": done as an optimal one-to-one assignment
   (scipy linear_sum_assignment on |overlap|) inside each connected component of the far-coupling graph, so
   exactly degenerate but uncoupled states (e.g. a resonant 'near' pair) can never be mixed by eigh.
4. Near test: |E_x - E_x'| < c J with both sides angular (2 pi GHz), J = 2 pi j_ghz, c = exchange_cut.
5. The exchange is only accepted on pairs listed in cz_pairs (ValueError otherwise), as the spec says.
6. TLS gamma uses f01 = f_q(phi) of §2 at the CURRENT flux (piecewise constant), the 1-2 jump uses
   f01 + alpha; 'fwhm_mhz' W and (f - f_t) * 1000 are both in MHz. tls / readout keys are read from the
   qubit's own dict (params["qubits"][q]["tls"]).
7. The pump happens when the pulse ENDS, after the pulse's evolution and before the next operation; a pulse
   with amplitude 0 gives eps = 0 (no pump).
8. Null T1 / T2 handled as in the base reference (null T2 -> no pure dephasing).
9. Readout decay: 'starting from the sampled level' read as: the decay starts at the beginning of the window
   (t = 0 of the window), the window has length w, and the time-average is over [0, w].
"""

from __future__ import annotations

import cmath
import math

import numpy as np
import qutip
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components

from tests.physics.qutip_reference import envelope, flux_frequency_ghz

TWO_PI = 2.0 * math.pi
PULSE_MAX_STEP_NS = 0.1
EXCHANGE_MAX_STEP_NS = 0.1  # resolves the exchange time phases (|f_ref,a - f_ref,b| up to ~1 GHz)
SOLVER_OPTIONS = {
    "method": "adams",
    "atol": 1e-12,
    "rtol": 1e-10,
    "nsteps": 100_000_000,
    "store_states": False,
    "store_final_state": True,
    "progress_bar": "",
}


def tls_rate(f_ghz: float, tls: dict) -> float:
    """gamma(f) of §8.4 in 1/ns."""
    t_peak_ns = float(tls["t1_us_at_peak"]) * 1000.0
    x = 2.0 * (f_ghz - float(tls["f_ghz"])) * 1000.0 / float(tls["fwhm_mhz"])
    return (1.0 / t_peak_ns) / (1.0 + x * x)


def _phase_coefficient(theta):
    def coefficient(t):
        return cmath.exp(1j * theta * t)

    return coefficient


class _Chip:
    def __init__(self, params: dict):
        self.L = int(params.get("n_levels", 3))
        self.qubits = params["qubits"]
        self.n = len(self.qubits)
        self.cz_pairs = {frozenset((int(a), int(b))) for a, b in params.get("cz_pairs") or []}
        self.nominal_cz_ns = float(params["nominal_cz_ns"])
        self.diag_terms = [(int(i), int(j), float(z)) for i, j, z in params.get("zz") or []]
        self.diag_terms += [(int(i), int(j), float(c)) for i, j, c in params.get("blockade") or []]
        self.exchange = []
        for a, b, j in params.get("exchange") or []:
            a, b = int(a), int(b)
            if frozenset((a, b)) not in self.cz_pairs:
                raise ValueError(f"exchange on ({a}, {b}) which is not in cz_pairs")
            self.exchange.append((a, b, TWO_PI * float(j)))
        cut = params.get("exchange_cut")
        self.cut = 20.0 if cut is None else float(cut)
        self.memory = params.get("memory")
        self.has_g = self.memory is not None
        self.dims = [self.L] * self.n + ([2] if self.has_g else [])
        self.dim_q = self.L**self.n
        self.dim = self.dim_q * (2 if self.has_g else 1)

        ident = qutip.qeye(self.L)
        self.b = []
        for q in range(self.n):
            f = [ident] * self.n + ([qutip.qeye(2)] if self.has_g else [])
            f[q] = qutip.destroy(self.L)
            self.b.append(qutip.tensor(*f))
        self.num = [bq.dag() * bq for bq in self.b]
        self.ident = qutip.tensor(*([ident] * self.n + ([qutip.qeye(2)] if self.has_g else [])))
        if self.has_g:
            self.g_low = qutip.tensor(*([ident] * self.n + [qutip.destroy(2)]))
            self.n_g = self.g_low.dag() * self.g_low
        # level tuples of every qubit basis state (qubit 0 most significant)
        self.levels = [np.unravel_index(i, [self.L] * self.n) for i in range(self.dim_q)]

    # ---- frequencies, Hamiltonian, collapse operators
    def f_ref(self, q):
        return float(self.qubits[q]["f_max_ghz"])

    def freq(self, q, flux):
        qp = self.qubits[q]
        return flux_frequency_ghz(
            float(qp["f_max_ghz"]), float(qp["alpha_ghz"]), float(qp["asym"]), flux[q]
        )

    def static_h(self, flux):
        h = 0 * self.ident
        for q, qp in enumerate(self.qubits):
            h += TWO_PI * (self.freq(q, flux) - self.f_ref(q)) * self.num[q]
            h += (TWO_PI * float(qp["alpha_ghz"]) / 2.0) * self.num[q] * (self.num[q] - self.ident)
        for i, j, z in self.diag_terms:
            h += TWO_PI * z * self.num[i] * self.num[j]
        if self.has_g:
            h += (
                TWO_PI
                * float(self.memory["chi_ghz"])
                * self.num[int(self.memory["host"])]
                * self.n_g
            )
        return h

    def exchange_terms(self):
        terms = []
        for a, b, jj in self.exchange:
            theta = TWO_PI * (self.f_ref(a) - self.f_ref(b))
            op = jj * self.b[a].dag() * self.b[b]
            terms.append([op, _phase_coefficient(theta)])
            terms.append([op.dag(), _phase_coefficient(-theta)])
        return terms

    def c_ops(self, flux):
        ops = []
        for q, qp in enumerate(self.qubits):
            t1, t2 = qp.get("t1_us"), qp.get("t2_us")
            t1_ns = None if t1 is None else float(t1) * 1000.0
            t2_ns = None if t2 is None else float(t2) * 1000.0
            if t1_ns is not None and t2_ns is not None and t2_ns > 2.0 * t1_ns * (1 + 1e-12):
                raise ValueError(f"qubit {q}: T2 > 2 T1")
            g1 = 0.0 if t1_ns is None else 1.0 / t1_ns
            gphi = 0.0 if t2_ns is None else max(1.0 / t2_ns - 0.5 * g1, 0.0)
            if g1 > 0:
                ops.append(math.sqrt(g1) * self.b[q])
            if gphi > 0:
                ops.append(math.sqrt(2.0 * gphi) * self.num[q])
            tls = qp.get("tls")
            if tls is not None:
                f01 = self.freq(q, flux)
                proj = self._level_op(q)
                ops.append(math.sqrt(tls_rate(f01, tls)) * proj(0, 1))
                if self.L >= 3:
                    f12 = f01 + float(qp["alpha_ghz"])
                    ops.append(math.sqrt(2.0 * tls_rate(f12, tls)) * proj(1, 2))
        if self.has_g and self.memory.get("t1_us") is not None:
            ops.append(math.sqrt(1.0 / (float(self.memory["t1_us"]) * 1000.0)) * self.g_low)
        return ops

    def _level_op(self, q):
        def proj(i, j):  # |i><j| on qubit q
            f = [qutip.qeye(self.L)] * self.n + ([qutip.qeye(2)] if self.has_g else [])
            f[q] = qutip.basis(self.L, i) * qutip.basis(self.L, j).dag()
            return qutip.tensor(*f)

        return proj

    # ---- dressed basis (§8.1)
    def _energies(self, flux, g, true_energies):
        """Diagonal energies (angular) of the qubit basis states, for memory state g."""
        e = np.zeros(self.dim_q)
        chi = float(self.memory["chi_ghz"]) if self.has_g else 0.0
        host = int(self.memory["host"]) if self.has_g else -1
        for idx, lv in enumerate(self.levels):
            val = 0.0
            for q, qp in enumerate(self.qubits):
                f = self.freq(q, flux) if true_energies else self.freq(q, flux) - self.f_ref(q)
                val += TWO_PI * f * lv[q] + math.pi * float(qp["alpha_ghz"]) * lv[q] * (lv[q] - 1)
            for i, j, z in self.diag_terms:
                val += TWO_PI * z * lv[i] * lv[j]
            if g == 1:
                val += TWO_PI * chi * lv[host]
            e[idx] = val
        return e

    def _dressing_block(self, flux, g, true_energies):
        """S_true (or the literal static S) on the qubit space for memory state g."""
        e = self._energies(flux, g, true_energies)
        h = np.diag(e).astype(float)
        index = {tuple(int(v) for v in lv): i for i, lv in enumerate(self.levels)}
        for a, b, jj in self.exchange:
            for i, lv in enumerate(self.levels):
                xa, xb = int(lv[a]), int(lv[b])
                if xb < 1 or xa >= self.L - 1:
                    continue
                new = [int(v) for v in lv]
                new[a] += 1
                new[b] -= 1
                k = index[tuple(new)]
                if abs(e[i] - e[k]) < self.cut * jj:
                    continue  # near: not dressed
                h[k, i] += jj * math.sqrt(xa + 1) * math.sqrt(xb)
                h[i, k] += jj * math.sqrt(xa + 1) * math.sqrt(xb)
        s = np.zeros((self.dim_q, self.dim_q), dtype=complex)
        adj = (np.abs(h - np.diag(np.diag(h))) > 0).astype(int)
        ncomp, labels = connected_components(adj, directed=False)
        for c in range(ncomp):
            idx = np.flatnonzero(labels == c)
            if len(idx) == 1:
                s[idx[0], idx[0]] = 1.0
                continue
            _, vecs = np.linalg.eigh(h[np.ix_(idx, idx)])
            rows, cols = linear_sum_assignment(-np.abs(vecs))  # rows: basis state, cols: eigvec
            for r, col in zip(rows, cols, strict=True):
                v = vecs[:, col]
                v = v * (abs(v[r]) / v[r])  # overlap with its basis state real positive
                s[idx, idx[r]] = v
        return s

    def dressing(self, flux, t, literal=False):
        """Full-space unitary S (columns = dressed states in bare per-qubit-frame components) at time t."""
        blocks = []
        for g in range(2 if self.has_g else 1):
            s = self._dressing_block(flux, g, true_energies=not literal)
            if not literal:
                omega = np.array(
                    [
                        sum(TWO_PI * self.f_ref(q) * lv[q] for q in range(self.n))
                        for lv in self.levels
                    ]
                )
                d = np.exp(-1j * omega * t)
                s = (d.conj()[:, None] * s) * d[None, :]  # D^dag S D
            blocks.append(s)
        if not self.has_g:
            full = blocks[0]
        else:
            full = sum(
                np.kron(blk, np.diag([1.0 * (g == 0), 1.0 * (g == 1)]))
                for g, blk in enumerate(blocks)
            )
        return qutip.Qobj(full, dims=[self.dims, self.dims])

    def cz_projector_phase(self, a, b, theta):
        diag = np.ones(self.dim_q, dtype=complex)
        for i, lv in enumerate(self.levels):
            if lv[a] == 1 and lv[b] == 1:
                diag[i] = cmath.exp(1j * theta)
        if self.has_g:
            diag = np.kron(diag, np.ones(2))
        return qutip.Qobj(np.diag(diag), dims=[self.dims, self.dims])


def _evolve(chip, rho, flux, t0, duration, drive_terms=None, max_step=None):
    if duration <= 0.0:
        return rho
    h0 = chip.static_h(flux)
    terms = chip.exchange_terms() + (drive_terms or [])
    hamiltonian = qutip.QobjEvo([h0, *terms]) if terms else h0
    if chip.exchange:
        max_step = EXCHANGE_MAX_STEP_NS if max_step is None else min(max_step, EXCHANGE_MAX_STEP_NS)
    options = dict(SOLVER_OPTIONS)
    if max_step is not None:
        options["max_step"] = max_step
    out = qutip.mesolve(
        hamiltonian, rho, [t0, t0 + duration], c_ops=chip.c_ops(flux), options=options
    ).final_state
    return 0.5 * (out + out.dag())


def _drive_terms(chip, q, op, t_start):
    amplitude = float(op["amplitude"])
    phase = float(op.get("phase_rad", 0.0) or 0.0)
    drag = float(op.get("drag", 0.0) or 0.0)
    duration = float(op["duration_ns"])
    k_q = float(chip.qubits[q]["drive_ghz_per_au"])
    delta = TWO_PI * (float(op["frequency_ghz"]) - chip.f_ref(q))

    def drive(t):
        tau = min(max(t - t_start, 0.0), duration)
        g, dg = envelope(tau, duration)
        return (
            TWO_PI * k_q * amplitude * (g + 1j * drag * dg) * cmath.exp(-1j * (delta * t - phase))
        )

    bq = chip.b[q]
    return [[0.5 * bq.dag(), drive], [0.5 * bq, lambda t: drive(t).conjugate()]]


def _pump(chip, rho, op):
    kappa = float(chip.memory["absorb_per_au_ns"])
    eps = 1.0 - math.exp(-kappa * abs(float(op["amplitude"])) * float(op["duration_ns"]))
    if eps <= 0.0:
        return rho
    qid = [qutip.qeye(chip.L)] * chip.n
    p0 = qutip.basis(2, 0) * qutip.basis(2, 0).dag()
    p1 = qutip.basis(2, 1) * qutip.basis(2, 1).dag()
    k0 = qutip.tensor(*qid, math.sqrt(1.0 - eps) * p0 + p1)
    k1 = qutip.tensor(*qid, math.sqrt(eps) * qutip.basis(2, 1) * qutip.basis(2, 0).dag())
    return k0 * rho * k0.dag() + k1 * rho * k1.dag()


def _simulate(params, operations, *, rho0=None, flux0=None, full=False, literal_dressing=False):
    """Core loop. rho0: optional initial BARE state on the full space (qubits (x) g), ket or dm, numpy or
    Qobj, defined at t = 0 with fluxes flux0 (default all 0). full=True returns the dressed rho including g."""
    chip = _Chip(params)
    flux = [0.0] * chip.n if flux0 is None else [float(f) for f in flux0]
    if rho0 is None:
        ket = qutip.tensor(
            *[qutip.basis(chip.L, 0)] * chip.n + ([qutip.basis(2, 0)] if chip.has_g else [])
        )
        rho = qutip.ket2dm(ket)
    else:
        arr = rho0.full() if isinstance(rho0, qutip.Qobj) else np.asarray(rho0, dtype=complex)
        if arr.ndim == 1 or arr.shape[1] == 1:
            arr = np.outer(arr.ravel(), arr.ravel().conj())
        rho = qutip.Qobj(arr, dims=[chip.dims, chip.dims])
    t = 0.0

    def dress(fl, tt):
        return chip.dressing(fl, tt, literal=literal_dressing)

    for op in operations:
        kind = op["op"]
        if kind == "set_flux":
            new = list(flux)
            new[int(op["qubit"])] = float(op["flux"])
            u = dress(new, t) * dress(flux, t).dag()
            rho = u * rho * u.dag()
            flux = new
        elif kind == "idle":
            d = float(op["duration_ns"])
            rho = _evolve(chip, rho, flux, t, d)
            t += d
        elif kind == "pulse":
            q = int(op["qubit"])
            d = float(op["duration_ns"])
            terms = _drive_terms(chip, q, op, t)
            rho = _evolve(chip, rho, flux, t, d, terms, max_step=min(PULSE_MAX_STEP_NS, d / 50.0))
            t += d
            if chip.has_g and q == int(chip.memory["host"]):
                rho = _pump(chip, rho, op)
        elif kind == "cz":
            a, b = (int(x) for x in op["qubits"])
            if a == b:
                raise ValueError("cz needs two distinct qubits")
            d = op.get("duration_ns")
            d = chip.nominal_cz_ns if d is None else float(d)
            rho = _evolve(chip, rho, flux, t, d / 2.0)
            t += d / 2.0
            if frozenset((a, b)) in chip.cz_pairs:
                s = dress(flux, t)
                u = s * chip.cz_projector_phase(a, b, math.pi * d / chip.nominal_cz_ns) * s.dag()
                rho = u * rho * u.dag()
            rho = _evolve(chip, rho, flux, t, d / 2.0)
            t += d / 2.0
        else:
            raise ValueError(f"unknown operation {kind!r}")

    s = dress(flux, t)
    rho = s.dag() * rho * s
    rho = 0.5 * (rho + rho.dag())
    if full or not chip.has_g:
        return np.asarray(rho.full(), dtype=complex)
    return np.asarray(rho.ptrace(list(range(chip.n))).full(), dtype=complex)


def reference_density_matrix_laws(params: dict, operations: list[dict]) -> np.ndarray:
    """Final rho of the qubits (3^N x 3^N, per-qubit frames, dressed basis of §8.1, memory traced out)."""
    return _simulate(params, operations)


def reference_iq_samples(level, centers, sigma, decay_us, window_ns, shots, rng):
    """Monte-Carlo of §8.5 for one qubit prepared in `level`. Returns (I, Q), each of shape (shots,).

    Each shot: draw the exponential waiting time in each level (rate l / T_r) one after the other, add up
    the time spent at each centre inside [0, w], divide by w, then add Gaussian noise sigma in I and Q.
    """
    centers = np.asarray(centers, dtype=complex)
    z = np.empty(shots, dtype=complex)
    if decay_us is None:
        z[:] = centers[level]
    else:
        t_r = float(decay_us) * 1000.0
        w = float(window_ns)
        for s in range(shots):
            t, lvl, acc = 0.0, int(level), 0.0 + 0.0j
            while t < w:
                if lvl == 0:
                    acc += centers[0] * (w - t)
                    break
                dwell = rng.exponential(t_r / lvl)
                stay = min(dwell, w - t)
                acc += centers[lvl] * stay
                t += dwell
                lvl -= 1
            z[s] = acc / w
    i = z.real + sigma * rng.standard_normal(shots)
    q = z.imag + sigma * rng.standard_normal(shots)
    return i, q
