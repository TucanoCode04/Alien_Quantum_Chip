"""The physics core: evolves the chip's density matrix ρ through a circuit (Notes §4–9).

ROLE IN THE PACKAGE
    params.py (BaseParams)  ──▶  engine.py (ChipState, run_operations)  ──▶  readout.py (ρ → IQ points)
                                                                        └─▶  simulator.py (scoring uses ρ directly)
    tests/physics/test_vs_qutip.py compares `simulate_density_matrix` with an independent QuTiP model.

WHAT IS SIMULATED
    N transmons, 3 levels each (|0>, |1>, |2> = the transmon's lowest ENERGY eigenstates, not charge states).
    ρ is a 3^N × 3^N matrix (243 × 243 for 5 qubits), written in a frame where every qubit rotates at its own
    zero-flux frequency f_max (Notes §4). Basis index of |n_0 n_1 … n_{N-1}> = Σ n_q · 3^(N−1−q) (qubit 0 leftmost).

WHY IT IS FAST (and still exact where it matters)
    * Most terms that couple qubits (static ZZ, the blockade, the far part of the exchange J) are DIAGONAL in
      this basis. The only non-diagonal coupling is the NEAR-resonant exchange (couplings.py, Notes §7.1).
    * "Blocks": an operation touches a small ACTIVE set of qubits A (a pulse: the driven qubit, plus any pair
      that is near resonance). For each configuration c of the other qubits the problem is a small
      3^|A| × 3^|A| one (3×3 for a lone pulse), so we propagate many small blocks at once instead of one
      243×243 matrix (Notes §6). The active qubits are put in a COMMON rotating frame (the drive's, or their
      mean frequency) so that the drive and the exchange are time-independent there.
    * Decoherence is local: one 9×9 "superoperator" per qubit, exponentiated exactly (Notes §8).
    * Free evolution (idle, the halves of a CZ) is EXACT for any duration, cross terms included (Notes §9):
      relaxation and dephasing never change an element's "coherence index" d = x − y (x, y = the row and column
      basis states), and for fixed d a cross term Σ χ_ij n_i n_j acts like Σ_i (ω_i/2)(x_i + y_i) with
      ω_i = Σ_j χ_ij d_j, i.e. a sum of single-qubit terms. So every qubit evolves with its own 9×9
      superoperator, chosen by its neighbours' d (which never changes).
    * With a near-resonant pair, free evolution is cut in chunks: exact local evolution (as above) around an
      exact unitary "kick" of the exchange (`_exchange_kick`); only the ordering of decoherence and exchange inside
      a chunk is approximated (error ~ chunk × J / T1, checked by brute force in tests/physics/test_m3.py).
    * The MEMORY law (a hidden two-level mode g on a host qubit, Notes §14.2) costs only a factor 2: g is pumped
      incoherently and coupled diagonally, so it never holds a superposition and ρ is two BRANCHES (g = 0, g = 1),
      each a 243 × 243 matrix (`_br`). Branch 1 is the same chip with the host's frequency raised by χ_g. In free
      evolution the decay of g between the branches is integrated exactly (`_free_joint`).
"""

import itertools
import math
from functools import lru_cache

import numpy as np
from scipy.linalg import expm

from .couplings import pair_energies, split_exchange
from .params import BaseParams

# Time step inside a pulse, ns. We work in the drive frame, where only the smooth Gaussian envelope changes
# in time, so a piecewise-constant (midpoint) step of 0.5 ns is accurate to ~1e-4 (checked against QuTiP:
# worst case 5.5e-4, the same as with 0.2 ns, where decoherence splitting dominates).
DT_PULSE_NS = 0.5
# ... and at least this many steps per pulse: short pulses are strong (a 6 ns π-pulse has a ~7× larger Rabi
# frequency than a 40 ns one) and the midpoint error grows like (Ω dt)². 0.5 ns steps on a 6 ns pulse gave
# P2 = 0.0907 instead of 0.0942 (independent QuTiP reference); 80 steps: error < 2e-4. A 40 ns pulse is unchanged.
MIN_PULSE_STEPS = 80
# Free evolution with a near-resonant exchange is cut in chunks of at most this length (ns): only the
# ordering of decoherence and exchange inside a chunk is approximated (brute force, T1 = 5 µs: < 3e-3 up to 25 ns).
DT_EXCHANGE_NS = 40.0
# The chunk error is only the ordering of decoherence vs the exchange (the Hamiltonian part is exact), ∝ Γ·J·dt²:
# chunks shrink as √(GAMMA_REF/Γ) when a cluster qubit decays faster than GAMMA_REF (Γ = its T1 and T2 only,
# never the TLS at its current frequency: see ChipState._decay_rate).
# Dev chip, resonant pair, against 2 ns chunks: 20 ns ≤ 7e-5, 40 ns ≈ 2.5e-4, 100 ns 1.5e-3.
# Inside a pulse, decoherence is applied in chunks such that (largest coupling rate) × chunk <= this phase.
# Needed with a big χ (blockade): a relaxation jump changes the conditional phase, so its timing matters. The
# error grows like Γ·T·(rate·chunk)² (Γ = decay rate of the coupled qubits), so the phase allowed shrinks as
# √(GAMMA_REF/Γ) when a coupled qubit decays faster than GAMMA_REF (T1, T2; not the TLS). Dev chip, against
# chunks of 0.1 rad: 1 rad ≤ 2e-5, 3 rad ≤ 1.6e-4 (and the GHZ 2× faster), no chunks 1.3e-3.
DISSIPATION_PHASE = 3.0
# Memory branch 1 is folded into branch 0 when its weight (probability that g is still excited) drops below this.
BRANCH_DROP = 1e-9
# A far-exchange pair is simulated inside a pulse block when the pulse would leave behind more than this amplitude
# of its dressing (ChipState._dressed_by).
PAIR_TOL = (
    1e-3  # dev chip, against blocks with every pair: ≤ 3e-4 (GHZ, random circuits, 6 ns pulses)
)
GAMMA_REF = 1 / 20_000.0  # 1/ns: T1, T2 of 20 µs
# Bound on the drive/decoherence splitting error of one pulse (Γ·T·φ_d²/12); the real error is ~10× smaller
# (1000 ns drives against an independent Lindblad, tests/physics/test_m6.py).
DRIVE_SPLIT_TOL = 2e-3
# Cap on the drive chunks of one pulse. Reached only by pulses with many Rabi turns (a 1000 ns full-amplitude pulse
# on a strong line: ~170 turns), where the measured error is far below the bound because it averages out over turns.
MAX_DRIVE_CHUNKS = 200
TWO_PI = 2 * math.pi


# ---------- single-qubit building blocks ----------


@lru_cache(maxsize=8)
def _ladder(levels: int) -> tuple[np.ndarray, np.ndarray]:
    """Lowering operator b (b|n> = √n |n−1>) and number operator n = b†b, as levels×levels matrices.

    For 3 levels: b = [[0,1,0],[0,0,√2],[0,0,0]], n = diag(0, 1, 2). Cached: built once."""
    b = np.diag(np.sqrt(np.arange(1, levels, dtype=float)), k=1).astype(complex)
    return b, b.conj().T @ b


def _liouvillian(
    h: np.ndarray,
    gamma1: float,
    gamma_phi: float,
    levels: int,
    omega: float = 0.0,
    extra: tuple = (),
) -> np.ndarray:
    """The generator 𝓛 of ONE qubit's master equation, as a (levels²×levels²) matrix (Notes §8).

    dρ/dt = −i[h, ρ] + γ1·D[b]ρ + 2Γφ·D[n]ρ  (− i(ω/2){n, ρ} if `omega`),   D[L]ρ = LρL† − ½{L†L, ρ}.
    To turn "superoperators" (things acting on ρ) into a plain matrix we flatten ρ row by row ("vec") and use
        vec(A ρ B) = (A ⊗ Bᵀ) vec(ρ)        (⊗ = np.kron).
    Then ρ(t) = expm(𝓛 t) ρ(0) exactly (see `_superop`).
      h:      the qubit's own Hamiltonian (diagonal: detuning and anharmonicity), rad/ns
      gamma1: 1/T1 → relaxation, jump operator b (THIS is where γ1 enters the physics)
      gamma_phi: Γφ → pure dephasing, jump operator n with rate 2Γφ (THIS is where Γφ enters)
      omega:  the conditioned cross term of Notes §9 (0 when the qubit has no ZZ partner)
      extra:  more jump operators as (L, rate) pairs (the TLS defect: |0><1| and √2|1><2|, Notes §15.1)
    """
    b, n = _ladder(levels)
    eye = np.eye(levels)
    lv = -1j * (np.kron(h, eye) - np.kron(eye, h.T))  # −i[h, ρ] = −i hρ + i ρh
    if omega:
        lv += -0.5j * omega * (np.kron(n, eye) + np.kron(eye, n.T))  # −i(ω/2)(nρ + ρn)
    for op, rate in ((b, gamma1), (n, 2 * gamma_phi), *extra):
        if rate > 0:
            ld = op.conj().T @ op  # L†L
            # rate · (L ρ L† − ½ L†L ρ − ½ ρ L†L)
            lv += rate * (
                np.kron(op, op.conj()) - 0.5 * np.kron(ld, eye) - 0.5 * np.kron(eye, ld.T)
            )
    return lv


def _embed(op: np.ndarray, op_qubits: list[int], active: list[int], levels: int) -> np.ndarray:
    """Write an operator acting on `op_qubits` (in that order) as a matrix on the whole active set `active`
    (identity on the other active qubits), with the active-set basis ordered like `active`."""
    m, p = len(active), len(op_qubits)
    order = list(op_qubits) + [q for q in active if q not in op_qubits]
    full = np.kron(op, np.eye(levels ** (m - p)))
    perm = [order.index(q) for q in active]
    t = full.reshape((levels,) * (2 * m)).transpose(perm + [m + i for i in perm])
    return t.reshape(levels**m, levels**m)


def _envelope(tau: np.ndarray, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """Pulse shape g(τ) and its derivative ġ(τ), for 0 <= τ <= T (Notes §5).

    A Gaussian of width σ = T/4 centred at T/2, "lifted" (its value at the edges subtracted) so that it starts
    and ends exactly at 0, then rescaled to peak 1. ġ is needed for DRAG."""
    sigma = duration / 4
    e0 = math.exp(-((duration / 2) ** 2) / (2 * sigma**2))  # Gaussian value at the edges
    x = tau - duration / 2
    gauss = np.exp(-(x**2) / (2 * sigma**2))
    return (gauss - e0) / (1 - e0), -x / sigma**2 * gauss / (1 - e0)


# ---------- the simulator ----------


class ChipState:
    """One shot of the chip: the density matrix ρ, the flux of every qubit, and the clock t (ns).

    Operations are applied in order with `apply(op)`; each one updates ρ (and t / flux)."""

    def __init__(self, params: BaseParams):
        """Start in |00…0>, flux 0 everywhere, t = 0, and precompute what every operation needs."""
        self.p = params
        self.n = params.n_qubits
        self.levels = params.n_levels
        self.dim = self.levels**self.n  # size of the Hilbert space (243 for 5 qubits)
        # occ[q, idx] = level of qubit q in basis state number idx. Used to build every diagonal quantity.
        self.occ = np.indices((self.levels,) * self.n).reshape(self.n, -1)
        self._computational = np.all(self.occ <= 1, axis=0)  # basis states with no |2>
        self.flux = [0.0] * self.n
        self.t = 0.0  # absolute time since the start of the shot: the drive phases refer to it (Notes §5)
        rho0 = np.zeros((self.dim, self.dim), dtype=complex)
        rho0[0, 0] = 1.0  # |00…0><00…0|
        # MEMORY LAW (Notes §14.2): ρ is kept as two BRANCHES, the hidden mode g in |0> and in |1> (g never holds a
        # superposition, so there is nothing else). Branch 1 is None until a pulse on the host first excites g.
        # `_cur` = the branch the internal methods act on; `rho` (the public one) = their sum (g traced out).
        self.memory = params.memory
        self._br: list = [rho0, None]
        self._cur = 0
        # reference frequency of every qubit's frame, rad/ns (Notes §4)
        self.wref = np.array([TWO_PI * q.f_max_ghz for q in params.qubits])
        # χ_ij in rad/ns, symmetric: static ZZ + blockade (flux-independent). The flux-dependent ZZ from the
        # exchange is added in `_update_couplings`.
        self.chi_static = np.zeros((self.n, self.n))
        for i, j, ghz in [*params.zz, *params.blockade]:
            self.chi_static[i, j] += TWO_PI * ghz
            self.chi_static[j, i] += TWO_PI * ghz
        # the cross terms of the exact free evolution (static: computed once)
        self.chi = self.chi_static
        self.e_cross = 0.5 * np.einsum("ix,ij,jx->x", self.occ, self.chi, self.occ)
        self._groups = [self._omega_groups(q) for q in range(self.n)]
        self._superops: dict = {}  # cache of exponentiated 9×9 superoperators
        self._free_cache: dict = {}  # (q, duration) → its free-evolution parts; cleared when the flux changes
        self._update_couplings()

    @property
    def _rho(self) -> np.ndarray:
        """The density matrix of the branch being worked on (see `_br`)."""
        return self._br[self._cur]

    @_rho.setter
    def _rho(self, value: np.ndarray) -> None:
        self._br[self._cur] = value

    @property
    def rho(self) -> np.ndarray:
        """The chip's density matrix (the hidden memory mode traced out): what readout and scoring see."""
        return self._br[0] if self._br[1] is None else self._br[0] + self._br[1]

    @rho.setter
    def rho(self, value: np.ndarray) -> None:
        """Replace the state (used by the playground): puts the memory mode back in |0>."""
        self._br, self._cur = [value, None], 0

    @property
    def _mem_cache(self) -> dict:
        """Memory-decay factors of `_free_joint` per duration (they depend on nothing else)."""
        if not hasattr(self, "_mem_factors"):
            self._mem_factors = {}
        return self._mem_factors

    def _live(self) -> list[int]:
        """The branches that exist (always 0; 1 once the memory mode has been excited)."""
        return [0] if self._br[1] is None else [0, 1]

    def _update_couplings(self) -> None:
        """(Re)compute everything that depends on the fluxes through the exchange J (Notes §7.1.1).

        For each exchange pair: the near-resonant part (kept exactly, `self.near`) and the far part's energy
        shifts. The frequency shift of each qubit goes into its local Hamiltonian (`self.shift`); everything
        else (the exchange ZZ ζ, |2> states, spectator-dependent shifts: all ≲ 1 MHz) into `self.e_resid`, a
        diagonal phase. Called at the start and after every flux change."""
        self._dress_cache = {}  # (k, active) → dressing of the pulse block; it changes with the flux
        self.shift = np.zeros(self.n)  # extra frequency of each qubit from the far exchange, rad/ns
        self.near = []  # [(a, b, 9×9 near-resonant exchange on the pair, index x_a·L + x_b)]
        # (a, b) → (spectators, (K, 9, 9) dressing of the pair by its far couplings, one per spectator config)
        self.dressing = {}
        lv = self.levels
        e_far = np.zeros(self.dim)  # total far-exchange shift of every basis state
        # MEMORY branch 1: the host is χ_g higher, so its far dressing with its exchange partners differs a little
        # (ζ and the shifts depend on the detuning). `mem_resid` = e_far(host + χ_g) − e_far(host): a diagonal that
        # branch 1 adds to its energies (Notes §14.2). Found 10 Dec: ignoring it gave ~1e-3 per CZ on a host
        # 288 MHz from its partner, against the independent reference.
        mem = self.memory
        mem_resid = np.zeros(self.dim)
        self._mem_factors = {}  # the memory factors of `_free_joint` depend on mem_resid: recompute them
        # ... and its part Σ shift_q x_q (exact, in the local Hamiltonians)
        local = np.zeros(self.dim)
        for a, b, j_ghz in self.p.exchange:
            qa, qb = self.p.qubits[a], self.p.qubits[b]
            # spectators: qubits with a ZZ/blockade to a or b; their state moves the pair's levels
            spect = [
                q
                for q in range(self.n)
                if q not in (a, b) and (self.chi_static[a, q] or self.chi_static[b, q])
            ]
            # all their configurations, (s, K); column 0 = all in |0> (K = 1 with no spectators)
            cfg = np.indices((lv,) * len(spect)).reshape(len(spect), lv ** len(spect))
            offsets = np.stack(
                [self.chi_static[a, spect] @ cfg, self.chi_static[b, spect] @ cfg], axis=1
            )
            pair = split_exchange(
                qa.frequency_ghz(self.flux[a]),
                qb.frequency_ghz(self.flux[b]),
                qa.alpha_ghz,
                qb.alpha_ghz,
                j_ghz,
                self.p.exchange_cut,
                lv,
                offsets / TWO_PI,
                self.chi_static[a, b] / TWO_PI,
                near_configs=np.all(cfg <= 1, axis=0),
            )
            k_of_state = (
                np.ravel_multi_index(tuple(self.occ[spect]), (lv,) * len(spect)) if spect else 0
            )
            e_far += pair.shifts[k_of_state, self.occ[a], self.occ[b]]
            if mem is not None and mem.chi_ghz and mem.host in (a, b):
                up_a, up_b = (mem.chi_ghz, 0.0) if mem.host == a else (0.0, mem.chi_ghz)
                shifted = split_exchange(
                    qa.frequency_ghz(self.flux[a]) + up_a,
                    qb.frequency_ghz(self.flux[b]) + up_b,
                    qa.alpha_ghz,
                    qb.alpha_ghz,
                    j_ghz,
                    self.p.exchange_cut,
                    lv,
                    offsets / TWO_PI,
                    self.chi_static[a, b] / TWO_PI,
                    near_configs=np.all(cfg <= 1, axis=0),
                )
                mem_resid += (shifted.shifts - pair.shifts)[k_of_state, self.occ[a], self.occ[b]]
            local += pair.s_a * self.occ[a] + pair.s_b * self.occ[b]
            self.shift[a] += pair.s_a
            self.shift[b] += pair.s_b
            self.dressing[(a, b)] = (spect, pair.dressing)  # one S per spectator configuration
            if np.any(pair.near):
                self.near.append((a, b, pair.near))
        # the rest: exchange ZZ, |2> states, spectator-dependent shifts → a diagonal phase (see _free_exact)
        self.e_resid = e_far - local
        self.mem_resid = mem_resid if np.any(mem_resid) else None
        # the qubits that currently interact through a near-resonant exchange
        self.cluster = sorted({q for a, b, _ in self.near for q in (a, b)})

    def _omega_groups(self, q: int) -> list[tuple[float, np.ndarray]]:
        """Prepare the exact free evolution of qubit q in the presence of cross terms (Notes §9).

        For every element ρ[x, y] the conditioned frequency is ω_q = Σ_j χ_qj (x_j − y_j), which depends only
        on the OTHER qubits' indices. We compute it for all elements and group the elements by its value
        (only a few distinct values exist). Returns [(ω, columns of qubit q's (9, rest) view), …].
        Without ZZ partners: one group with ω = 0 covering everything."""
        if not np.any(self.chi[q]):
            return [(0.0, slice(None))]
        shape = (self.levels,) * (2 * self.n)  # ρ as a tensor: N row indices then N column indices
        w = np.zeros(shape)
        grid = np.indices(shape)
        for j in np.nonzero(self.chi[q])[0]:
            w += self.chi[q, j] * (grid[j] - grid[self.n + j])  # χ_qj · (x_j − y_j)
        # same (9, rest) layout as _apply_conditioned; ω doesn't depend on qubit q's own indices
        rest = np.moveaxis(w, (q, self.n + q), (0, 1))[0, 0].ravel()
        values, inverse = np.unique(np.round(rest, 12), return_inverse=True)
        return [(float(v), np.nonzero(inverse == k)[0]) for k, v in enumerate(values)]

    # --- energies ---

    def detuning(self, q: int) -> float:
        """Δ_q = 2π(f_q(flux) − f_max) in rad/ns: how fast qubit q rotates in its frame. 0 at flux 0."""
        qp = self.p.qubits[q]
        return TWO_PI * (qp.frequency_ghz(self.flux[q]) - qp.f_max_ghz)

    def _local_h(self, q: int) -> np.ndarray:
        """Qubit q's own Hamiltonian in its frame, h = Δ·n + (α/2)·n(n−1) (Notes §4).

        Diagonal: energies 0, Δ, 2Δ + α of |0>, |1>, |2> (Δ includes the far-exchange shift, if any)."""
        lv = np.arange(self.levels)
        alpha = TWO_PI * self.p.qubits[q].alpha_ghz
        w = self.detuning(q) + self.shift[q]  # + the dispersive shift from far exchange partners
        return np.diag(w * lv + alpha / 2 * lv * (lv - 1)).astype(complex)

    def energies(self) -> np.ndarray:
        """The full static Hamiltonian H_0 (it is diagonal): one energy per basis state, rad/ns.

        In memory branch 1 (g excited) the host's frequency is higher by χ_g: + χ_g·n_host. (Free evolution does
        not use this: it handles the branch difference exactly in `_free_joint`; pulses and kicks do.)"""
        e = self.e_cross + self.e_resid
        for q in range(self.n):
            e += np.diag(self._local_h(q)).real[self.occ[q]]
        if self._cur == 1:
            e = e + TWO_PI * self.memory.chi_ghz * self.occ[self.memory.host]
            if self.mem_resid is not None:
                e = (
                    e + self.mem_resid
                )  # the host's dressing at its shifted frequency (_update_couplings)
        return e

    # --- local superoperators ---

    def _superop(self, q: int, t: float, with_h: bool, omega: float = 0.0) -> np.ndarray:
        """exp(𝓛 t) for qubit q: its exact evolution for time t (Notes §8). Cached.

        with_h=False gives decoherence only (used around pulses, where the Hamiltonian is handled by the
        pulse propagator); `omega` = the conditioned cross term (Notes §9)."""
        h = self._local_h(q) if with_h else np.zeros((self.levels,) * 2, complex)
        extra = self._tls_jumps(q)
        key = (q, tuple(np.round(np.diag(h).real, 12)), t, omega, tuple(r for _, r in extra))
        s = self._superops.get(key)
        if s is None:
            qp = self.p.qubits[q]
            lv = _liouvillian(h, qp.gamma1, qp.gamma_phi, self.levels, omega, extra)
            s = expm(lv * t)
            self._superops[key] = s
        return s

    def _tls_jumps(self, q: int) -> tuple:
        """The TLS defect's extra relaxation of qubit q at its CURRENT frequency (Notes §15.1): jump |0><1| at rate
        γ(f01), and √2|1><2| at rate γ(f12), f12 = f01 + α (each transition loses energy at its own frequency).
        f01 includes the far-exchange shift; a blockade partner's conditional shift is ignored: a known
        simplification (decided 10 Dec, code review). With the partner excited the qubit's line moves by χ but the
        defect's rate is still taken at the unshifted line, so a T1-vs-flux map taken with the partner excited sees
        the defect "move" by χ. Physically the defect sits at a fixed frequency; the grader must not count such a
        claim as false (Notes §15.1)."""
        tls = self.p.qubits[q].tls
        if tls is None:
            return ()
        qp = self.p.qubits[q]
        f01 = qp.frequency_ghz(self.flux[q]) + self.shift[q] / TWO_PI
        lv = self.levels
        lower01 = np.zeros((lv, lv), complex)
        lower01[0, 1] = 1.0
        out = [(lower01, tls.gamma(f01))]
        if lv > 2:
            lower12 = np.zeros((lv, lv), complex)
            lower12[1, 2] = math.sqrt(2)
            out.append((lower12, tls.gamma(f01 + qp.alpha_ghz)))
        return tuple(out)

    def _apply_local(self, q: int, s: np.ndarray) -> None:
        """Apply one 9×9 superoperator s to qubit q (all elements of ρ)."""
        self._apply_conditioned(q, [(s, slice(None))])

    def _apply_conditioned(self, q: int, parts) -> None:
        """Apply qubit-q superoperators to ρ, a different one per group of elements.

        Trick: view ρ as a tensor with one axis per qubit (rows) and one per qubit (columns), bring qubit q's
        row and column axes to the front, and flatten the rest: a (9, rest) matrix whose column number = which
        state the OTHER qubits are in (rows and columns). A local superoperator is then just `s @ that`.
        `parts` = [(s, cols)]: apply s to those columns only (cols chosen by `_omega_groups`)."""
        r = self._rho.reshape((self.levels,) * (2 * self.n))
        r = np.moveaxis(r, (q, self.n + q), (0, 1))
        shape = r.shape
        flat = r.reshape(self.levels**2, -1)
        out = np.empty_like(flat)
        for s, cols in parts:
            out[:, cols] = s @ flat[:, cols]
        self._rho = np.moveaxis(out.reshape(shape), (0, 1), (q, self.n + q)).reshape(
            self.dim, self.dim
        )

    def _dissipate(self, t: float, qubits=None) -> None:
        """Decoherence only (no Hamiltonian) for time t on `qubits` (default: all). Used around pulses."""
        if t <= 0:
            return
        for q in range(self.n) if qubits is None else qubits:
            qp = self.p.qubits[q]
            if qp.gamma1 or qp.gamma_phi or qp.tls is not None:
                self._apply_local(q, self._superop(q, t, with_h=False))

    # --- evolution ---

    def free(self, duration: float) -> None:
        """Free evolution for `duration` ns, then advance the clock. Used by `idle` and the halves of `cz`.

        No near-resonant exchange: H_0 + decoherence, exact for any duration (Notes §9).
        With one: chunks of ≤ DT_EXCHANGE_NS, each = exact free evolution around an exact exchange kick."""
        if duration <= 0:
            return
        if not self.near:
            self._free_joint(duration)
            self.t += duration
            return
        gam = max(self._decay_rate(q) for q in self.cluster)
        chunk = DT_EXCHANGE_NS * (min(1.0, math.sqrt(GAMMA_REF / gam)) if gam > 0 else 1.0)
        chunks = max(1, math.ceil(duration / chunk))
        dt = duration / chunks
        kicks = {}
        for b in self._live():  # each memory branch has its own energies (host shifted in branch 1)
            self._cur = b
            kicks[b] = self._exchange_kick(dt)
        self._cur = 0
        self._free_joint(dt / 2)
        for c in range(chunks):
            for b in self._live():
                self._cur = b
                self.apply_blocks(self.cluster, kicks[b](self.t))
            self._cur = 0
            self._free_joint(dt / 2 if c == chunks - 1 else dt)
            self.t += dt

    def _free_joint(self, duration: float) -> None:
        """Exact free evolution of both memory branches, with the decay of g in between (Notes §14.2).

        The branches differ only by χ_g·n_host (diagonal, commutes with the whole free evolution F of
        `_free_exact`), so branch 1 evolves as F∘Φ, Φ: ρ[x,y] → e^{−iχ_g d t}ρ[x,y], d = x_host − y_host. g decays
        from 1 to 0 at rate γ at a random time t; integrating over t exactly:
            ρ0(T) = F(T)[ρ0 + M∘ρ1],  M = γ(1 − e^{−(γ+iχd)T})/(γ + iχd)
            ρ1(T) = F(T)[e^{−γT} Φ(T)∘ρ1]
        Exact (no splitting), whatever T."""
        if self._br[1] is not None:
            factors = self._mem_cache.get(
                duration
            )  # depend on the duration only: chunks reuse them
            if factors is None:
                mem = self.memory
                d = self.occ[mem.host][:, None] - self.occ[mem.host][None, :]
                w = TWO_PI * mem.chi_ghz * d  # branch 1's extra frequency on ρ[x, y]: χ_g·d ...
                if self.mem_resid is not None:  # ... + its dressing difference (_update_couplings)
                    w = w + self.mem_resid[:, None] - self.mem_resid[None, :]
                z = mem.gamma + 1j * w  # (γ + iχd), elementwise
                decay = np.exp(-z * duration)
                with np.errstate(invalid="ignore", divide="ignore"):
                    m = np.where(np.abs(z) > 0, mem.gamma * (1 - decay) / z, 0.0)
                factors = self._mem_cache[duration] = (m, decay)
            m, decay = factors
            self._br[0] = self._br[0] + m * self._br[1]
            self._br[1] = decay * self._br[1]
            if np.trace(self._br[1]).real < BRANCH_DROP:
                # g has (almost surely) decayed: fold the rest into branch 0 and stop simulating branch 1.
                # Error ≤ its weight (the host frequency is off by χ_g only in that fraction of the shots).
                self._br[0] = self._br[0] + self._br[1]
                self._br[1] = None
        for b in self._live():
            self._cur = b
            self._free_exact(duration)
        self._cur = 0

    def _free_exact(self, duration: float) -> None:
        """H_0 (diagonal, cross terms included) + decoherence for `duration` (Notes §9).

        Exact, except for the far-exchange residual `e_resid` (exchange ZZ, shifts of |2> states such as |20>
        pushed by |11>, shifts that depend on a blockade spectator): a diagonal phase that does not fit the local
        trick, applied half before and half after (it commutes with H_0; only the timing of a relaxation jump
        relative to it is approximated, a second-order error). Long waits are cut in chunks so that
        residual × chunk <= DISSIPATION_PHASE on the computational (0/1) states: states with a |2> carry larger
        residuals (MHz with two |2>) but only after leakage, with tiny populations."""
        resid = self.e_resid
        has = bool(np.any(resid))
        rmax = float(np.abs(resid[self._computational]).max()) if has else 0.0
        chunks = 1 if rmax == 0 else max(1, math.ceil(rmax * duration / DISSIPATION_PHASE))
        dt = duration / chunks
        if has:
            half = np.exp(-0.5j * resid * dt)
            half_op = (
                half[:, None] * half.conj()[None, :]
            )  # ρ[x, y] → e^{−i(R_x − R_y)dt/2} ρ[x, y]
        for _ in range(chunks):
            if has:
                self._rho *= half_op
            for q in range(self.n):
                parts = self._free_cache.get((q, dt))
                if parts is None:
                    parts = [(self._superop(q, dt, True, w), cols) for w, cols in self._groups[q]]
                    self._free_cache[(q, dt)] = parts
                self._apply_conditioned(q, parts)
            if has:
                self._rho *= half_op

    def _block_setup(self, active: list[int], w_common: float):
        """What the block propagators need for the active qubits A, in a frame where all of A rotate at the
        common angular frequency `w_common` (the other qubits stay in their own frames).

        Returns (e, k, v):
          e[c, s] = H_0 energy of the basis state (configuration c of the others, state s of A), our frame;
          k[s]    = Σ_{q∈A} (w_common − w_ref,q) x_q: the frame change, ψ_ours(t) = e^{−i k t} ψ_common(t);
          v       = the near-resonant exchange inside A (zeros if none), a (3^|A| × 3^|A|) matrix.
        In the common frame the Hamiltonian of block c is diag(e[c] − k) + v (+ the drive): time-independent,
        because v and the drive both move excitations only inside A (Notes §6, §7.1.1)."""
        m, lv = len(active), self.levels
        e = np.moveaxis(self.energies().reshape((lv,) * self.n), active, range(self.n - m, self.n))
        e = e.reshape(-1, lv**m)
        occ_a = np.indices((lv,) * m).reshape(m, -1)
        k = sum((w_common - self.wref[q]) * occ_a[i] for i, q in enumerate(active))
        v = np.zeros((lv**m, lv**m), dtype=complex)
        for a, b, near in self.near:
            if a in active and b in active:
                v += _embed(near, [a, b], active, lv)
        return e, np.asarray(k, dtype=float), v

    def _exchange_kick(self, dt: float):
        """The exchange part of a chunk of free evolution, as a function of the chunk's start time t0.

        Exact unitary of H_0 + exchange over [t0, t0+dt] on the cluster (all diagonal energies included),
        U = e^{−ik(t0+dt)} U_common e^{ik t0}, then with H_0 "taken out" on both sides:
        W = e^{iH_0 dt/2} U e^{iH_0 dt/2}. So free(dt/2)·W·free(dt/2) = U exactly when there is no decoherence."""
        active = self.cluster
        w_common = float(np.mean(self.wref[active]))
        e, k, v = self._block_setup(active, w_common)
        h = v[None] + np.einsum("cs,st->cst", e - k, np.eye(len(k)))
        w, vec = np.linalg.eigh(h)
        u_common = (vec * np.exp(-1j * w * dt)[:, None, :]) @ vec.conj().transpose(0, 2, 1)
        half = np.exp(0.5j * e * dt)  # e^{iH_0 dt/2} on each block

        def kick(t0: float) -> np.ndarray:
            left = half * np.exp(-1j * k * (t0 + dt))[None]
            right = half * np.exp(1j * k * t0)[None]
            return left[:, :, None] * u_common * right[:, None, :]

        return kick

    def pulse_unitary(self, op: dict) -> np.ndarray:
        """The unitary of a pulse, as blocks U[c, a, b] on the active set `self.pulse_active` (Notes §6).

        Active set A = the driven qubit k, plus the qubits of any near-resonant exchange pair (usually just k).
        c = configuration of the other qubits, a, b = states of A.
        1. Go to the DRIVE frame: all of A rotate at the drive frequency ω_d. There the drive depends on time
           only through the smooth envelope, and the exchange (if any) is time-independent.
        2. For each configuration c the Hamiltonian is a small matrix:
           diag(energies − Σ_{q∈A}(ω_d − ω_ref,q) x_q) + exchange + ½(E(τ)·b_k† + E*(τ)·b_k),
           E(τ) = 2πK·amp·(g + i·drag·ġ)·e^{i·phase}.
        3. Split the pulse into steps of ≤ DT_PULSE_NS (at least MIN_PULSE_STEPS), E at each step's midpoint.
           In the 𝒮 frame (where the drive is local on k), each step is e^{−iO dt/2} L_m e^{−iO dt/2}: L_m the
           exact exponential of all diagonal terms + drive (3×3 blocks), O the exchange couplings (~J, small).
           See `_pulse_steps`.
        4. Come back to the qubit frames: U = R(t_end) · U' · R(t_start)†, R(t) = exp(−i k t), with the ABSOLUTE
           clock t: this is what keeps the drive phase continuous over a whole sequence."""
        u = None
        for _, u in self._pulse_steps(self._pulse_setup(op), every=None):
            pass  # keep only the final propagator
        return u

    def pulse_trajectory(self, op: dict, every: int = 1):
        """Like `pulse_unitary`, but yields (τ, U up to τ) every `every` steps: the pulse seen while it acts.

        Used by the playground (tools/playground) to draw populations / Bloch vectors during a pulse; apply the
        blocks with `apply_blocks(self.pulse_active, U)`."""
        yield from self._pulse_steps(self._pulse_setup(op), every=every)

    def _pulse_setup(self, op: dict) -> dict:
        """Steps 1–2 of `pulse_unitary`: the static part of every block in the drive frame, the drive operator
        and samples, the time step, the frame vector k. Sets `self.pulse_active`."""
        k, duration = op["qubit"], float(op["duration_ns"])
        qp = self.p.qubits[k]
        steps = max(MIN_PULSE_STEPS, math.ceil(duration / DT_PULSE_NS))
        dt = duration / steps
        tau = (np.arange(steps) + 0.5) * dt  # midpoints of the steps
        g, gdot = _envelope(tau, duration)
        amp = TWO_PI * qp.drive_ghz_per_au * op["amplitude"]  # peak Rabi frequency, rad/ns
        drive = amp * (g + 1j * op.get("drag", 0.0) * gdot) * np.exp(1j * op.get("phase_rad", 0.0))
        w_drive = TWO_PI * op["frequency_ghz"]
        # the driven qubit, every near-resonant pair, and every exchange pair whose dressing this pulse would
        # leave behind (non-adiabatically) by more than PAIR_TOL
        active = sorted({k, *self.cluster, *self._dressed_by(k, np.abs(drive), tau, dt, w_drive)})
        self.pulse_active = active
        e, kvec, v = self._block_setup(active, w_drive)
        return {
            "static": v[None] + np.einsum("cs,st->cst", e - kvec, np.eye(len(kvec))),
            "dress": self._block_dressing(k, active),  # (C or 1, D, D) unitary 𝒮, or None
            "pos": active.index(k),
            "drive": drive,
            "dt": dt,
            "k": kvec,
        }

    def _dressed_by(
        self, k: int, rate: np.ndarray, tau: np.ndarray, dt: float, w_drive: float
    ) -> list[int]:
        """Qubits to simulate inside the pulse block on k because of the exchange dressing (Notes §6).

        The engine's basis is dressed by the far exchange, with admixtures ε = g·J/δ (δ = detuning of a far
        transition, g = √((x_a+1)x_b)). A slow pulse carries the dressing along; a pulse whose spectrum reaches δ
        leaves part of it behind, a real excitation of the pair (leakage into |20>, a flip of the partner) that
        exists only if the pair is in the block. Two kinds of pairs (a, b) depend on k:
          * k ∈ (a, b) (a partner): the admixtures ε themselves;
          * k is a SPECTATOR (k has a ZZ/blockade with a or b): driving k changes δ, so the admixture changes by
            Δε = g·J·|1/δ_{k=0} − 1/δ_{k=1}|.
        The residue is a joint process (a drive photon flips k AND moves the pair's excitation), driven by the
        dressed drive element ~ε·E(t). Its energy mismatch is the pair transition δ plus k's own detuning from the
        drive Δ_k, which is conditional (a blockade partner excited moves k's line by χ). To first order the
        amplitude is ≈ ε·F(δ ± Δ_k), F(ν) = |∫ θ'(t) e^{iνt} dt|, θ' = the Rabi rate |E(t)| (F(0) = the rotation
        angle; F falls off once the pulse is slow on 1/ν). A pair goes into the block if any of its far
        transitions, for any spectator configuration (0/1) and any of k's conditional detunings, has residue >
        PAIR_TOL. Validated against blocks with every such pair inside (tests/physics/test_m6.py)."""
        # k's conditional detunings from the drive: its line moved by every ZZ/blockade partner in 0 or 1
        wk = TWO_PI * self.p.qubits[k].frequency_ghz(self.flux[k]) + self.shift[k]
        partners = [q for q in range(self.n) if self.chi_static[k, q]]
        det_k = {
            wk
            + sum(self.chi_static[k, q] * x for q, x in zip(partners, bits, strict=True))
            - w_drive
            for bits in itertools.product((0, 1), repeat=len(partners))
        }
        if self.memory is not None and self.memory.host == k:
            det_k |= {d + TWO_PI * self.memory.chi_ghz for d in det_k}

        def spectral(delta: float) -> float:
            return max(
                abs(np.sum(rate * np.exp(1j * (delta + sgn * dk) * tau))) * dt
                for dk in det_k
                for sgn in (1, -1)
            )

        lv = self.levels
        js = {(a, b): TWO_PI * j for a, b, j in self.p.exchange}
        out = set()
        for (a, b), (spect, _) in self.dressing.items():
            if k not in (a, b) and k not in spect:
                continue
            jj = js.get((a, b), js.get((b, a)))
            fa = self.p.qubits[a].frequency_ghz(self.flux[a])
            fb = self.p.qubits[b].frequency_ghz(self.flux[b])
            base = pair_energies(fa, fb, self.p.qubits[a].alpha_ghz, self.p.qubits[b].alpha_ghz, lv)
            base = base + self.chi_static[a, b] * np.outer(np.arange(lv), np.arange(lv))
            spect = list(spect)

            def deltas(cfg: dict, a=a, b=b, base=base) -> list[tuple[float, float]]:
                oa = sum(self.chi_static[a, q] * x for q, x in cfg.items())
                ob = sum(self.chi_static[b, q] * x for q, x in cfg.items())
                e = base + oa * np.arange(lv)[:, None] + ob * np.arange(lv)[None, :]
                return [
                    (math.sqrt((xa + 1) * xb), e[xa + 1, xb - 1] - e[xa, xb])
                    for xa in range(lv - 1)
                    for xb in range(1, lv)
                ]

            worst = 0.0
            for bits in itertools.product((0, 1), repeat=len(spect)):
                cfg = dict(zip(spect, bits, strict=True))
                if k in (a, b):
                    for g, d in deltas(cfg):
                        if abs(d) >= self.p.exchange_cut * jj:  # far (near ones are in the cluster)
                            worst = max(worst, g * jj / abs(d) * spectral(d))
                elif cfg[k] == 0:
                    for (g, d0), (_, d1) in zip(deltas(cfg), deltas({**cfg, k: 1}), strict=True):
                        if min(abs(d0), abs(d1)) >= self.p.exchange_cut * jj:
                            change = g * jj * abs(1 / d0 - 1 / d1)
                            worst = max(worst, change * max(spectral(d0), spectral(d1)))
            if worst > PAIR_TOL:
                out.update((a, b))
        return sorted(out)

    def _block_dressing(self, k: int, active: list[int]) -> np.ndarray | None:
        """The dressing 𝒮 restricted to the pulse block, (C, D, D) over the configurations c of the qubits
        outside (or (1, D, D) if it does not depend on them); None if no pair involves k.

        𝒮 = product over the pairs that involve k (see `_dressed_by`) of Σ_cfg |cfg><cfg|_spectators ⊗ S_cfg.
        The other pairs commute with b_k and cancel in 𝒮† b_k 𝒮. If all their members are in the block, 𝒮 is
        diagonal in the qubits outside (spectators only): one unitary per outside configuration, exactly."""
        key = (k, tuple(active))
        if key in self._dress_cache:
            return self._dress_cache[key]
        lv = self.levels
        # only pairs with BOTH members in the block: for a pair left (even half) outside by `_dressed_by`, the
        # part of its S diagonal in the outside member does not diagonalise the static Hamiltonian, and going to
        # its frame would create spurious couplings ~ε·Δ (seen: 8e-3 on the dev GHZ). Left-out pairs lose only the
        # partner-dependent drive strength, O(ε²·θ) with ε·F(δ) < PAIR_TOL.
        pairs = [
            pr
            for pr, (spect, _) in self.dressing.items()
            if (k in pr or k in spect) and pr[0] in active and pr[1] in active
        ]
        if not pairs:
            self._dress_cache[key] = None
            return None
        outside = sorted(
            {q for pr in pairs for q in self.dressing[pr][0]} - set(active)
        )  # spectators only
        space = sorted(set(active) | set(outside))
        dress = np.eye(lv ** len(space), dtype=complex)
        for pr in pairs:
            dress = dress @ self._pair_dressing_on(pr, space)
        if not outside:
            out = dress[None]
        else:
            m, p_n = len(space), len(outside)
            out_ax = [space.index(q) for q in outside]
            in_ax = [space.index(q) for q in active]
            t = dress.reshape((lv,) * (2 * m)).transpose(
                out_ax + [m + i for i in out_ax] + in_ax + [m + i for i in in_ax]
            )
            t = t.reshape(lv**p_n, lv**p_n, lv ** len(active), lv ** len(active))
            per_cfg = t[np.arange(lv**p_n), np.arange(lv**p_n)]  # (outside configs, D, D)
            # map every configuration c of the non-active qubits (in increasing qubit order) to its config
            rest = [q for q in range(self.n) if q not in active]
            occ_rest = np.indices((lv,) * len(rest)).reshape(len(rest), -1)
            pidx = np.ravel_multi_index(
                tuple(occ_rest[[rest.index(q) for q in outside]]), (lv,) * p_n
            )
            out = per_cfg[pidx]
        self._dress_cache[key] = out
        return out

    def _pair_dressing_on(self, pr: tuple[int, int], space: list[int]) -> np.ndarray:
        """The dressing of pair `pr` as a matrix on the qubits `space` (which must contain the pair and its
        spectators): Σ_cfg |cfg><cfg|_spectators ⊗ S_cfg(pair), identity on the other qubits of `space`."""
        lv = self.levels
        spect, s_all = self.dressing[pr]
        n_cfg = len(s_all)
        block = np.zeros((n_cfg * lv * lv, n_cfg * lv * lv), dtype=complex)
        for c in range(
            n_cfg
        ):  # spectators first (configuration index = ravel over `spect`), then a, b
            block[c * lv * lv : (c + 1) * lv * lv, c * lv * lv : (c + 1) * lv * lv] = s_all[c]
        return _embed(block, [*spect, *pr], space, lv)

    def _pulse_steps(self, s: dict, every, reset: bool = False):
        """Steps 3–4 of `pulse_unitary`: multiply the step propagators; yield (τ, U back in the qubit frames)
        every `every` steps (None = only at the end). reset=True: each yielded U covers only the steps since the
        previous yield (used to interleave decoherence inside a pulse)."""
        static, dress, dt, kvec, pos = s["static"], s["dress"], s["dt"], s["k"], s["pos"]
        lv = self.levels
        n_c, dim = static.shape[0], static.shape[1]
        m_act = round(math.log(dim, lv))
        # Work in the 𝒮 frame (bare-like basis), where the drive is local on k: H' = 𝒮 H_0 𝒮† + X(τ), with
        # X = ½(E b_k† + E* b_k). Split H_0' = D + O: D = its DIAGONAL part (all energies, anharmonicity, ZZ,
        # blockade), O = the off-diagonal rest (exchange couplings, ~J). D + X is block-diagonal over the states
        # of the other block qubits: a batch of exact 3×3 exponentials L_m = e^{−i(D + X_m)dt}. Each step is
        #     U_m = P L_m P',   P = e^{−i(D+O)dt/2} e^{+iD dt/2},   P' = e^{+iD dt/2} e^{−i(D+O)dt/2},
        # exact when X = 0 (then U_m = e^{−i(D+O)dt}), with an error only from [X, O] ∝ Ω·J otherwise (the big
        # diagonal terms never enter a commutator). Over many steps U = 𝒮† P L_N K L_{N−1} K … K L_1 P' 𝒮,
        # K = P'P. Without exchange in the block, O = 0, P = P' = 1: exactly the midpoint propagator.
        hp = static if dress is None else dress @ static @ dress.conj().transpose(0, 2, 1)
        diag = np.real(np.einsum("cii->ci", hp))
        if np.abs(hp - np.einsum("ci,ij->cij", diag, np.eye(dim))).max() > 0:
            w, v = np.linalg.eigh(hp)
            g = (v * np.exp(-0.5j * w * dt)[:, None, :]) @ v.conj().transpose(
                0, 2, 1
            )  # e^{−i(D+O)dt/2}
            dh = np.exp(0.5j * diag * dt)  # e^{+iD dt/2}
            p_l, p_r = g * dh[:, None, :], dh[:, :, None] * g  # P, P'
        else:
            p_l = p_r = None
        if dress is None:
            left, right = p_l, p_r
        else:
            sd = dress.conj().transpose(0, 2, 1)
            left = sd if p_l is None else sd @ p_l  # 𝒮† P
            right = dress if p_r is None else p_r @ dress  # P' 𝒮
        kk = None if p_l is None else p_r @ p_l  # K
        # K comes from the static part only (energies + exchange), which conserves the total number of
        # excitations of the block: K is block-diagonal by excitation-number sector (blocks of ≤ 51 states
        # for 5 qubits instead of 243), so K·W is done sector by sector (exact, ~25× fewer operations).
        k_sectors = []
        if kk is not None:
            n_exc = np.indices((lv,) * m_act).reshape(m_act, -1).sum(0)
            for n_e in np.unique(n_exc):
                idx = np.flatnonzero(n_exc == n_e)
                k_sectors.append((idx, kk[:, idx[:, None], idx[None, :]]))

        def apply_k(wm):
            out = np.empty_like(wm)
            for idx, k_s in k_sectors:
                out[:, idx, :] = k_s @ wm[:, idx, :]
            return out

        b, _ = _ladder(lv)
        # D + X_m on each 3×3 block (c, r = state of the other block qubits): (N, C, R, 3, 3)
        d_loc = np.moveaxis(diag.reshape((n_c,) + (lv,) * m_act), 1 + pos, -1).reshape(n_c, -1, lv)
        x = 0.5 * (
            s["drive"][:, None, None] * b.conj().T[None]
            + np.conj(s["drive"])[:, None, None] * b[None]
        )
        h_loc = x[:, None, None] + np.einsum("cri,ij->crij", d_loc, np.eye(lv))[None]
        wl, vl = np.linalg.eigh(h_loc)
        loc = (vl * np.exp(-1j * wl * dt)[..., None, :]) @ np.swapaxes(vl, -1, -2).conj()
        shape = (n_c,) + (lv,) * m_act + (dim,)
        n_r = dim // lv

        def apply_local(lm, wm):  # L_m (C, R, 3, 3) acting on the rows of W (axis of qubit k)
            t = np.moveaxis(wm.reshape(shape), 1 + pos, m_act).reshape(n_c, n_r, lv, dim)
            t = (lm @ t).reshape((n_c,) + (lv,) * m_act + (dim,))
            return np.moveaxis(t, m_act, 1 + pos).reshape(n_c, dim, dim)

        eye = np.broadcast_to(np.eye(dim, dtype=complex), (n_c, dim, dim))
        wmat = None  # running product L_m K … K L_1 since the last reset
        t0 = t_start = self.t
        n_steps = len(s["drive"])
        for m in range(1, n_steps + 1):
            if wmat is None:
                wmat = apply_local(loc[m - 1], eye)
            else:
                wmat = apply_local(loc[m - 1], wmat if kk is None else apply_k(wmat))
            if m == n_steps or (every and m % every == 0):
                u = wmat if left is None else left @ wmat @ right
                # step 4: back to the qubit frames with the absolute clock, U = R(t1) U' R(t0)†
                t1 = t_start + m * dt
                yield (
                    m * dt,
                    u
                    * np.exp(-1j * kvec * t1)[None, :, None]
                    * np.exp(1j * kvec * t0)[None, None, :],
                )
                if reset:
                    wmat, t0 = None, t1

    def apply_blocks(self, qubits, u: np.ndarray) -> None:
        """ρ → U ρ U† for a block unitary U[c, a, b] acting on the qubits `qubits` (an int or a sorted list).

        Reorder ρ's axes so that it reads ρ[(c, a), (c', a')] (other qubits first, the block's qubits last, for
        rows and columns), then ρ'[(c,a),(c',a')] = Σ_{b,b'} U_c[a,b] ρ[(c,b),(c',b')] U_{c'}*[a',b'] (Notes §6)."""
        qs = [qubits] if isinstance(qubits, int) else list(qubits)
        m = len(qs)
        src = qs + [self.n + q for q in qs]
        dst = list(range(self.n - m, self.n)) + list(range(2 * self.n - m, 2 * self.n))
        r = np.moveaxis(self._rho.reshape((self.levels,) * (2 * self.n)), src, dst)
        shape = r.shape
        c, d = u.shape[0], u.shape[1]
        # (batched BLAS matmuls; einsum does not use BLAS here and was 10× slower on big blocks)
        r = (u @ r.reshape(c, d, c * d)).reshape(c, d, c, d)  # U from the left
        r = r.transpose(2, 0, 1, 3).reshape(c, c * d, d) @ u.conj().transpose(
            0, 2, 1
        )  # U† from the right
        r = r.reshape(c, c, d, d).transpose(1, 2, 0, 3)
        self._rho = np.moveaxis(r.reshape(shape), dst, src).reshape(self.dim, self.dim)

    # --- the operations (one method per op name of the API) ---

    def pulse(self, op: dict) -> None:
        """A drive pulse. Decoherence is interleaved with the unitary ("Strang splitting", Notes §8): half before,
        the unitary, half after. With strong couplings (blockade χ, near exchange) the pulse is cut in chunks so
        that (rate × chunk) <= DISSIPATION_PHASE, because then WHEN a relaxation happens matters.
        Error ~ (T/T1)·(rotation)²/12 ≈ 1e-4 without couplings (checked against QuTiP)."""
        duration = float(op["duration_ns"])
        live = self._live()
        setups = {}
        for b in live:  # memory branch 1 sees the host shifted by χ_g: its own block Hamiltonians
            self._cur = b
            setups[b] = self._pulse_setup(op)
        self._cur = 0
        setup = setups[0]
        active = self.pulse_active
        mem = self.memory
        # qubits whose relaxation timing matters: the block and anything strongly coupled to it
        coupled = {*active, *(q for a in active for q in np.nonzero(np.abs(self.chi[a]) > 0)[0])}
        # With the memory live, the host's two branches drift apart at χ_g while g decays, during ANY pulse, not only
        # one in the host's block: the decay must be interleaved with that drift (found 10 Dec, κ raised on the
        # challenge chip: ~1e-3 per pulse on another qubit against the independent reference when the decay of g
        # only came half before, half after). So the host joins the timing argument whenever both branches live.
        mem_live = len(live) == 2 and bool(mem.chi_ghz)
        if mem_live:
            coupled.add(mem.host)
        coupled = sorted(coupled)
        rate = max(
            [float(np.abs(self.chi[np.ix_(coupled, coupled)]).max())]
            + [float(np.abs(nr).max()) for *_, nr in self.near]
            # the decay of g changes the host's frequency mid-pulse: same timing argument as a blockade
            + ([TWO_PI * abs(mem.chi_ghz)] if mem_live else [])
        )
        n_steps = len(setup["drive"])
        dt = setup["dt"]
        gam = max(
            [self._decay_rate(q) for q in coupled] + ([mem.gamma] if mem_live else [])  # g decays
        )
        # Two cadences (Notes §8). per_chi: the timing argument above, for the block AND everything χ-coupled to it.
        # per_drv: the drive's own commutator with decoherence, which only the block (the rotated qubits) needs.
        per_chi = n_steps
        if rate > 0:
            phase = (
                DISSIPATION_PHASE * min(1.0, math.sqrt(GAMMA_REF / gam))
                if gam > 0
                else DISSIPATION_PHASE
            )
            per_chi = min(n_steps, max(1, int(phase / rate / dt)))
        # The drive itself (found 9 Dec by the independent black-box test: a 1000 ns 2π pulse came back to |0>
        # exactly; dephasing did nothing during a drive). Decoherence does not commute with a transverse rotation,
        # so it goes inside the pulse, every φ_d of Rabi rotation. The splitting error is ≲ Γ·T·φ_d²/12 (Notes §8),
        # so φ_d = √(12·DRIVE_SPLIT_TOL/(Γ·T)), at most DISSIPATION_PHASE. Detuning is a Z rotation, which commutes
        # with T1 and dephasing: only |E| counts. Γ = the decay of the block's qubits only: the hidden mode g and
        # the χ partners matter for the timing argument, not for this commutator.
        per_drv = n_steps
        drive_rate = float(np.abs(setup["drive"]).max())
        gam_d = max(self._decay_rate(q) for q in active)
        if drive_rate > 0 and gam_d > 0:
            phase_d = min(DISSIPATION_PHASE, math.sqrt(12 * DRIVE_SPLIT_TOL / (gam_d * duration)))
            # at most MAX_DRIVE_CHUNKS: on a pulse with many Rabi turns the per-turn errors average out (Notes §8)
            per_drv = min(
                n_steps, max(1, int(phase_d / drive_rate / dt), n_steps // MAX_DRIVE_CHUNKS)
            )
        per_chunk = min(per_chi, per_drv)
        others = [q for q in range(self.n) if q not in coupled]
        if per_chunk >= n_steps:  # no chunks: everyone gets decoherence half before, half after
            inner, outer, around = None, [], []
        elif per_drv < per_chi:  # the drive sets the pace: only the block every chunk
            inner = list(active)
            outer = [q for q in coupled if q not in active] if per_chi < n_steps else []
            around = others + (
                [q for q in coupled if q not in active] if per_chi >= n_steps else []
            )
        else:
            inner, outer, around = coupled, [], others
        m = max(1, per_chi // per_chunk)  # chunks per outer (χ-cadence) super-chunk
        self._dissipate_all(duration / 2, around)
        pending, last, pending_o = 0.0, 0.0, 0.0
        gens = {b: self._pulse_steps(setups[b], every=per_chunk, reset=True) for b in live}
        for i, steps in enumerate(zip(*(gens[b] for b in live))):
            tau = steps[0][0]
            step = tau - last
            if outer and i % m == 0:  # Strang at the super-chunk level for the χ-coupled qubits
                span = min(m * per_chunk, n_steps - i * per_chunk) * dt
                self._dissipate_all(pending_o + span / 2, outer)
                pending_o = span / 2
            self._dissipate_all(pending + step / 2, inner, g_decay=True)
            for b, (_, u) in zip(live, steps):
                self._cur = b
                self.apply_blocks(active, u)
            self._cur = 0
            pending, last = step / 2, tau
        self._dissipate_all(pending, inner, g_decay=True)
        if outer:
            self._dissipate_all(pending_o, outer)
        self._dissipate_all(duration / 2, around)
        self.t += duration
        if mem is not None and op["qubit"] == mem.host:
            # the pulse excites the memory mode with probability ε (incoherently): weight 0 → 1
            eps = mem.absorb(op["amplitude"], duration)
            if eps > 0:
                moved = eps * self._br[0]
                self._br[1] = moved if self._br[1] is None else self._br[1] + moved
                self._br[0] = self._br[0] - moved

    def _decay_rate(self, q: int) -> float:
        """Decoherence rate of qubit q used to size the chunks (1/ns): its own T1 and pure dephasing.

        Deliberately WITHOUT the TLS at the current frequency (security pass, 9 Dec): with it, a qubit parked on
        its defect made the simulation ~5× slower inside a zone 0.007 flux wide, too narrow for the platform's
        time bounds to find, so a request there was stopped and refunded: a free "is there a defect here?". Now
        the cost depends on the qubit, never on its flux. Price: on the defect the chunks are coarser than the
        decay calls for. Worst case found (a qubit parked on its TLS, where its 1→2 line also meets a coupled
        partner, 2 µs idle): ~1e-3 from the independent QuTiP reference, inside the 2e-3 target, in a state that
        has decayed anyway (a sub-µs T1 there); ~1e-5 elsewhere (Notes §6, §7.1.1; the reference tests)."""
        qp = self.p.qubits[q]
        return (qp.gamma1 or 0.0) + (qp.gamma_phi or 0.0)

    def _dissipate_all(self, t: float, qubits, g_decay: bool = False) -> None:
        """`_dissipate` on every memory branch; with g_decay, also the decay of g (weight 1 → 0) over t. Inside a
        pulse the Hamiltonian is in the pulse unitaries, so this is decoherence only."""
        for b in self._live():
            self._cur = b
            self._dissipate(t, qubits)
        self._cur = 0
        if g_decay and t > 0 and self._br[1] is not None and self.memory.gamma:
            p = 1 - math.exp(-self.memory.gamma * t)
            self._br[0] = self._br[0] + p * self._br[1]
            self._br[1] = (1 - p) * self._br[1]

    def cz(self, op: dict) -> None:
        """CZ: free evolution T/2, an instant conditional phase, free evolution T/2 (Notes §7).

        Only hidden coupled pairs get the phase: every basis state with n_a = 1 AND n_b = 1 is multiplied by
        e^{iθ}, θ = π·T/T_nominal. Any other pair: just free evolution for T."""
        a, b = op["qubits"]
        duration = op.get("duration_ns") or self.p.nominal_cz_ns
        self.free(duration / 2)  # (free advances the clock)
        if self.p.is_coupled(a, b):
            theta = math.pi * duration / self.p.nominal_cz_ns
            mask = (self.occ[a] == 1) & (self.occ[b] == 1)
            ph = np.where(mask, np.exp(1j * theta), 1.0)  # diagonal unitary P
            for br in self._live():  # both memory branches (br, not b: b is the second qubit)
                self._br[br] = self._br[br] * (ph[:, None] * ph.conj()[None, :])  # ρ → P ρ P†
        self.free(duration / 2)

    def idle(self, op: dict) -> None:
        """Wait: free evolution (detuning, anharmonicity, ZZ, decoherence) for the given time."""
        self.free(float(op["duration_ns"]))  # (free advances the clock)

    def set_flux(self, op: dict) -> None:
        """Change a qubit's flux: instant, persists. Changes its frequency, hence its detuning Δ, and the
        exchange couplings that depend on frequency differences (near/far split, dispersive ZZ)."""
        self.flux[op["qubit"]] = float(op["flux"])
        self._free_cache = {}  # detunings (and maybe the groups) changed
        if self.p.exchange:
            self._update_couplings()

    def apply(self, op: dict) -> None:
        """Run one operation, dispatching on its name ("pulse", "cz", "idle", "set_flux")."""
        getattr(self, op["op"])(op)


def run_operations(params: BaseParams, operations: list[dict]) -> ChipState:
    """Simulate a whole circuit from |00…0> and return the final ChipState (ρ, flux, clock)."""
    state = ChipState(params)
    for op in operations:
        state.apply(op)
    return state


def simulate_density_matrix(params: dict | BaseParams, operations: list[dict]) -> np.ndarray:
    """Final density matrix only. The function the QuTiP tests compare (docs/physics_model.md §7)."""
    p = params if isinstance(params, BaseParams) else BaseParams.model_validate(params)
    return run_operations(p, operations).rho
