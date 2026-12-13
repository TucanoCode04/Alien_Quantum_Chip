"""From the final density matrix to the raw IQ points a participant receives (Notes §10).

ROLE IN THE PACKAGE
    engine.py (final ρ)  ──▶  readout.py  ──▶  simulator.py (wraps the arrays into a MeasurementResult)

TWO STEPS, EACH SHOT INDEPENDENTLY
    1. Quantum randomness (Born rule): draw which level every measured qubit ends up in, from the probabilities
       on the diagonal of ρ. All measured qubits are drawn TOGETHER, so correlations (e.g. GHZ: all 0 or all 1)
       are kept within a shot.
    2. Classical noise: turn each level into an (I, Q) point = that level's cloud centre + Gaussian noise.
       With the "readout decay" anomaly (`ReadoutParams.decay_us`) the level may decay DURING the integration
       window; the point is then the time-average of the centres visited (`_integrated_centers`), on the line
       between two clouds: a streak (Notes §15.2).
    Shots don't influence each other: shot s+1 is a fresh preparation of the same circuit (the chip resets).

All randomness comes from the `rng` the platform passes in (seeded per team and query), so a query can be
recomputed exactly later.
"""

import numpy as np

from .params import BaseParams


def measured_distribution(rho: np.ndarray, params: BaseParams, measure: list[int]) -> np.ndarray:
    """Joint probability of the levels of the MEASURED qubits only, with axes in the order of `measure`.

    ρ's diagonal gives the probability of every basis state of the whole chip, e.g. P(n0, n1, n2, n3, n4).
    If a team measures only qubits [0, 2], we need P(n0, n2): we "sum over the qubits not measured",
    i.e. P(n0, n2) = Σ over n1, n3, n4 of P(n0, n1, n2, n3, n4) (the marginal distribution).
    Example result for measure = [2, 0]: p[ℓ2, ℓ0] = probability that qubit 2 is in ℓ2 and qubit 0 in ℓ0.
    """
    n, levels = params.n_qubits, params.n_levels
    # diagonal of ρ = probabilities; clip tiny negative round-off; reshape to one axis per qubit
    p = np.clip(np.real(np.diag(rho)), 0.0, None).reshape((levels,) * n)
    others = tuple(q for q in range(n) if q not in measure)
    # marginalise: the remaining axes are the measured qubits, in increasing order
    p = p.sum(axis=others)
    kept = [q for q in range(n) if q in measure]
    p = np.transpose(p, [kept.index(q) for q in measure])  # reorder axes to follow `measure`
    return p / p.sum()  # renormalise (removes round-off)


def sample_iq(
    rho: np.ndarray, params: BaseParams, measure: list[int], shots: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate `shots` readouts. Returns I and Q arrays of shape (len(measure), shots).

    Row k belongs to qubit measure[k]; column s is shot s (the same shot for every row, so correlated)."""
    dist = measured_distribution(rho, params, measure)
    # step 1: one joint outcome per shot, drawn from the flattened joint distribution
    outcomes = rng.choice(dist.size, size=shots, p=dist.ravel())
    # levels[k, s] = level of qubit measure[k] in shot s
    levels = np.array(np.unravel_index(outcomes, dist.shape))
    # step 2: each level becomes a point of that qubit's cloud: centre + Gaussian noise
    i_pts = np.empty(levels.shape)
    q_pts = np.empty(levels.shape)
    for row, q in enumerate(measure):
        ro = params.qubits[q].readout
        centers = np.array(ro.centers)  # (3, 2): (I, Q) centre of level 0, 1, 2
        if ro.decay_us is None:
            c = centers[levels[row]]  # (shots, 2): the centre picked by each shot's level
        else:
            c = _integrated_centers(levels[row], centers, ro.decay_us * 1e3, ro.window_ns, rng)
        i_pts[row] = c[:, 0] + rng.normal(0.0, ro.sigma, shots)
        q_pts[row] = c[:, 1] + rng.normal(0.0, ro.sigma, shots)
    return i_pts, q_pts


def _integrated_centers(
    levels: np.ndarray,
    centers: np.ndarray,
    decay_ns: float,
    window_ns: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mean IQ point of each shot when the qubit can decay during the readout window (Notes §15.2).

    Level ℓ decays to ℓ−1 at rate ℓ/decay_ns (the √ℓ of b: |2> twice as fast), so |2> cascades 2 → 1 → 0. The
    integrated signal is the time-average of the centres over the window:
        point = Σ_ℓ' centre[ℓ'] × (time spent in ℓ' inside the window) / window.
    A shot that does not decay gives its own centre; one that decays at τ gives a point on the segment between
    the two clouds, at fraction τ/window from the lower one. Random draws only for shots that start above |0>."""
    out = centers[levels].astype(float)
    start = np.nonzero(levels > 0)[0]
    if start.size == 0:
        return out
    acc = np.zeros((start.size, 2))
    t = np.zeros(start.size)  # time already elapsed in the window
    lvl = levels[start].copy()
    while True:
        alive = (lvl > 0) & (t < window_ns)
        if not alive.any():
            break
        dwell = np.full(start.size, np.inf)
        dwell[alive] = rng.exponential(decay_ns / lvl[alive])
        stay = np.where(alive, np.minimum(dwell, window_ns - t), 0.0)
        acc += centers[lvl] * stay[:, None]
        t += stay
        lvl = np.where(alive & (t < window_ns), lvl - 1, lvl)
    rest = (
        window_ns - t
    )  # time spent in the final level (|0> after a full decay, or the level reached)
    acc += centers[lvl] * rest[:, None]
    out[start] = acc / window_ns
    return out
