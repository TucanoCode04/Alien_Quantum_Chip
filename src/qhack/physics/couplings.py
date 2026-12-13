"""Qubit–qubit couplings that depend on the flux: the exchange J split into "near" and "far" parts (Notes §7.1).

ROLE IN THE PACKAGE
    params.py (BaseParams.exchange, exchange_cut)  ──▶  couplings.py  ──▶  engine.py (ChipState._update_couplings)

THE IDEA (Notes §7.1.1)
    A coupled pair (a, b) has H_J = J (b_a† b_b + b_a b_b†). It moves one excitation between the two qubits, so it
    connects pair states (x_a, x_b) ↔ (x_a + 1, x_b − 1) with matrix element J·√(x_a + 1)·√x_b.
    For every such transition we look at the bare energy difference of the two states (real frequencies at the
    current flux, anharmonicity included):
      * NEAR  (|difference| < exchange_cut · J): the transition is kept EXACTLY; the engine propagates it.
        This gives swaps, avoided crossings (|10>↔|01>) and the "real CZ" physics (|11>↔|20>).
      * FAR: only its dispersive effect is kept: the energy shift δ of every pair state (to second order
        Σ |V_mn|² / (E_m − E_n); we compute it exactly by diagonalising the 9×9 pair Hamiltonian with the far
        couplings). From those shifts we read a frequency shift of each qubit and a static ZZ
        ζ = δ(1,1) − δ(1,0) − δ(0,1) + δ(0,0), which the engine adds to its diagonal Hamiltonian.
        The engine's basis is then the DRESSED one for far couplings (as a real readout measures): states
        follow the dressing adiabatically when the flux changes; near couplings are kept in the bare basis.
    The shifts of the states containing a |2> are not of that "frequency + ZZ" form (e.g. |20> is pushed by
    the nearby |11>), and with a blockade they depend on the state of the spectators: the engine keeps the
    full tables `shifts` as an exact diagonal (`ChipState.e_resid` holds what is beyond frequency + ZZ).
    Approximations: (1) the cut itself (a far transition's effect beyond the dressing is ≤ (1/cut)²);
    (2) pairs are treated one at a time: effects THROUGH two far couplings (a–b–c chain, strength ~J²/Δ ≈
    0.1 MHz) are neglected. They matter only at a next-nearest-neighbour collision (f_a ≈ f_c, or
    f_a ≈ f_c + α_c, e.g. |101> ≈ |002>): device files must avoid those at flux 0 (PLAN.md checklist).
"""

import math
from typing import NamedTuple

import numpy as np

TWO_PI = 2 * math.pi


def pair_energies(
    f_a: float, f_b: float, alpha_a: float, alpha_b: float, levels: int
) -> np.ndarray:
    """Bare energies (rad/ns) of the pair states (x_a, x_b), as a (levels, levels) array.

    E = Σ_q [2π f_q x_q + (2π α_q / 2) x_q (x_q − 1)], frequencies in GHz at the current flux."""
    lv = np.arange(levels)
    ea = TWO_PI * (f_a * lv + alpha_a / 2 * lv * (lv - 1))
    eb = TWO_PI * (f_b * lv + alpha_b / 2 * lv * (lv - 1))
    return ea[:, None] + eb[None, :]


class PairExchange(NamedTuple):
    """What `split_exchange` returns for one coupled pair (all energies in rad/ns, index x_a·L + x_b)."""

    near: np.ndarray  # (L², L²) near-resonant part of J(b_a†b_b + h.c.); zeros if none
    shifts: (
        np.ndarray
    )  # (K, L, L) far shift δ(x_a, x_b) of every pair state, one table per spectator config
    s_a: (
        float  # frequency shift of qubit a from the far transitions (|10> shift, spectators in |0>)
    )
    s_b: float  # frequency shift of qubit b (|01> shift, spectators in |0>)
    zeta: float  # static ZZ from the far transitions, ζ = δ(1,1) − δ(1,0) − δ(0,1) + δ(0,0) (spectators |0>)
    # (K, L², L²): one unitary S per spectator configuration k (column m = bare state m dressed). It depends on
    # the spectators at FIRST order: a blockade χ changes the pair detuning, hence the admixture J/Δ.
    dressing: np.ndarray


def split_exchange(
    f_a: float,
    f_b: float,
    alpha_a: float,
    alpha_b: float,
    j_ghz: float,
    cut: float,
    levels: int,
    offsets: np.ndarray | None = None,
    chi_ab: float = 0.0,
    near_configs: np.ndarray | None = None,
) -> PairExchange:
    """Split the exchange of one pair into its near (exact) and far (dispersive) parts (see PairExchange).

    Frequencies in GHz. `chi_ab` = a static ZZ/blockade on the pair itself (GHz, adds χ x_a x_b to the pair
    energies). `offsets` = (K, 2) frequency offsets (GHz) of a and b for every configuration of the
    SPECTATORS, the other qubits with a ZZ/blockade to a or b (offset_a = Σ_q χ_aq x_q). Row 0 must be the
    all-|0> configuration. `near_configs` (K bools, default all) = the configurations that may make a
    transition near (the engine passes those with every spectator in |0> or |1>: a spectator in |2> exists
    only after leakage, and its shifts are still exact). A big χ (blockade ~ α) moves the pair's levels by tens of MHz, so a transition that
    is far for bare energies can be resonant when a spectator is excited (e.g. |11>↔|20> with χ ≈ −(Δ+α)/2):
      * a transition is NEAR if it is near in ANY (allowed) configuration (kept exactly: always correct);
      * the far shifts δ are computed for every configuration (exact diagonalisation, `shifts[k]`);
      * s_a, s_b, ζ are those of configuration 0 (the engine handles the rest of `shifts` as an exact diagonal);
      * the dressing is computed for EVERY configuration (`dressing[k]`): its admixtures J/Δ change at first
        order with the spectators (e.g. Δ = 95 → 45 MHz when a blockade partner is excited)."""
    offsets = np.zeros((1, 2)) if offsets is None else np.asarray(offsets, dtype=float)
    near_configs = np.ones(len(offsets), bool) if near_configs is None else near_configs
    lv = np.arange(levels)
    j = TWO_PI * j_ghz
    lim = cut * j
    dim = levels * levels
    energies = [
        (
            pair_energies(f_a + oa, f_b + ob, alpha_a, alpha_b, levels)
            + TWO_PI * chi_ab * np.outer(lv, lv)
        ).ravel()
        for oa, ob in offsets
    ]
    near = np.zeros((dim, dim), dtype=complex)
    far = np.zeros((dim, dim))
    for xa in range(levels - 1):  # a gains one excitation ...
        for xb in range(1, levels):  # ... that b loses
            v = j * math.sqrt(xa + 1) * math.sqrt(xb)
            m, n = xa * levels + xb, (xa + 1) * levels + (xb - 1)
            is_near = any(
                abs(e[m] - e[n]) < lim for e, ok in zip(energies, near_configs, strict=True) if ok
            )
            target = near if is_near else far
            target[m, n] = target[n, m] = v
    # far part: EXACT dressed energies of diag(e) + far couplings (more accurate than 2nd order when
    # J/(Δ ± α) is not tiny). Each eigenvector is assigned to the bare state it overlaps most (unambiguous:
    # every far transition is > cut·J off resonance, so overlaps are ≥ 1 − 1/cut²).
    shifts = np.empty((len(offsets), levels, levels))
    dressing = np.zeros((len(offsets), dim, dim), dtype=complex)  # [k][:, m] = dressed bare state m
    for k, e in enumerate(energies):
        w, vec = np.linalg.eigh(np.diag(e) + far)
        owner = np.argmax(np.abs(vec) ** 2, axis=0)  # bare state each eigenvector belongs to
        dressed = np.empty(dim)
        dressed[owner] = w
        shifts[k] = (dressed - e).reshape(levels, levels)
        for col, m in enumerate(owner):
            dressing[k][:, m] = vec[:, col] * (abs(vec[m, col]) / vec[m, col])  # <m|m~> real > 0
    shifts -= shifts[0, 0, 0]  # a common energy offset is a global phase
    s_a, s_b = shifts[0, 1, 0], shifts[0, 0, 1]
    zeta = shifts[0, 1, 1] - s_a - s_b
    return PairExchange(near, shifts, float(s_a), float(s_b), float(zeta), dressing)


def zz_formula(f_a: float, f_b: float, alpha_a: float, alpha_b: float, j_ghz: float) -> float:
    """The textbook dispersive ZZ (Notes §7.1, eq. ζ), in GHz: 2J²(α_a+α_b) / ((Δ+α_a)(Δ−α_b)), Δ = f_a − f_b.
    Used by tests to check `split_exchange` when every transition is far."""
    d = f_a - f_b
    return 2 * j_ghz**2 * (alpha_a + alpha_b) / ((d + alpha_a) * (d - alpha_b))
