"""Independent QuTiP reference of the base chip (laws OFF), used only in tests.

Built from `docs/physics_model.md` ONLY (not from `src/qhack/physics/`), so that the fast simulator and this
file are unlikely to share mistakes. Correctness and readability over speed.

Conventions (docs/physics_model.md §1-§4):
- time in ns, frequencies in GHz, angular frequencies 2*pi*f in rad/ns, hbar = 1;
- 3-level transmons, qubit 0 is the leftmost tensor factor;
- every qubit in a frame rotating at its own f_max (fixed for the whole shot);
- operations run one after another on one absolute clock t (set_flux is instant).

Literal readings of the spec, noted where the spec is ambiguous:
- Drive phase (corrected spec): H_d = 1/2 [E e^{-i(delta t - phase)} b^dag + h.c.]: phase 0 rotates about
  +X, phase pi/2 about +Y (standard Bloch convention, <sigma_y> = -2 Im rho_01). See test_phase_axes.
- t1_us null and t2_us finite: pure dephasing Gamma_phi = 1/T2 (T1 term = 0).
  t2_us null and t1_us finite: "no decoherence of that kind" read as no pure dephasing (Gamma_phi = 0), so the
  0-1 coherence decays at 1/(2 T1) only. (The literal formula would give Gamma_phi = -1/(2 T1) < 0.)
- T2 > 2 T1 is rejected (the spec says the model requires T2 <= 2 T1).
- A CZ whose two qubits are equal is rejected (the contract docstring says "distinct qubits").
"""

from __future__ import annotations

import math

import numpy as np
import qutip

# Tight solver settings (rtol 1e-10 keeps the accumulated phase error of long flux-detuned idles ~1e-6).
# max_step resolves the pulse envelope and the drive carrier inside the frame.
PULSE_MAX_STEP_NS = 0.1
SOLVER_OPTIONS = {
    "method": "adams",
    "atol": 1e-12,
    "rtol": 1e-10,
    "nsteps": 10_000_000,
    "store_states": False,
    "store_final_state": True,
    "progress_bar": "",
}

TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------- spec formulas (§2, §3)


def flux_frequency_ghz(f_max: float, alpha: float, asym: float, flux: float) -> float:
    """f_q(phi) = (f_max - alpha) * [cos^2(pi phi) + d^2 sin^2(pi phi)]^(1/4) + alpha."""
    c = math.cos(math.pi * flux)
    s = math.sin(math.pi * flux)
    return (f_max - alpha) * (c * c + asym * asym * s * s) ** 0.25 + alpha


def envelope(tau: float, duration: float) -> tuple[float, float]:
    """Lifted Gaussian g(tau), peak 1, sigma = T/4, and its analytic derivative dg/dtau."""
    sigma = duration / 4.0
    mid = duration / 2.0
    e0 = math.exp(-(mid**2) / (2.0 * sigma**2))
    gauss = math.exp(-((tau - mid) ** 2) / (2.0 * sigma**2))
    g = (gauss - e0) / (1.0 - e0)
    dg = -(tau - mid) / sigma**2 * gauss / (1.0 - e0)
    return g, dg


def envelope_area(duration: float) -> float:
    """Integral of g over [0, T] (analytic). Used by tests to choose pi-pulse amplitudes."""
    sigma = duration / 4.0
    e0 = math.exp(-((duration / 2.0) ** 2) / (2.0 * sigma**2))
    gauss_area = (
        sigma * math.sqrt(2.0 * math.pi) * math.erf(duration / (2.0 * math.sqrt(2.0) * sigma))
    )
    return (gauss_area - e0 * duration) / (1.0 - e0)


# ---------------------------------------------------------------- operators


class _Chip:
    """Operators and parameters of an N-qubit chip of 3-level transmons."""

    def __init__(self, params: dict):
        self.n_levels = int(params.get("n_levels", 3))
        self.qubits = params["qubits"]
        self.n = len(self.qubits)
        self.dims = [self.n_levels] * self.n
        self.cz_pairs = {frozenset((int(a), int(b))) for a, b in params.get("cz_pairs", []) or []}
        self.nominal_cz_ns = float(params["nominal_cz_ns"])
        self.zz = [(int(i), int(j), float(z)) for i, j, z in (params.get("zz", []) or [])]

        ident = qutip.qeye(self.n_levels)
        b1 = qutip.destroy(self.n_levels)
        self.b = []
        for q in range(self.n):
            factors = [ident] * self.n
            factors[q] = b1
            self.b.append(qutip.tensor(*factors))
        self.num = [bq.dag() * bq for bq in self.b]
        self.ident = qutip.tensor(*([ident] * self.n))

        self.c_ops = self._collapse_operators()

    def _collapse_operators(self) -> list:
        c_ops = []
        for q, qp in enumerate(self.qubits):
            t1 = qp.get("t1_us")
            t2 = qp.get("t2_us")
            t1_ns = None if t1 is None else float(t1) * 1000.0
            t2_ns = None if t2 is None else float(t2) * 1000.0
            if t1_ns is not None and t2_ns is not None and t2_ns > 2.0 * t1_ns * (1 + 1e-12):
                raise ValueError(f"qubit {q}: T2 > 2 T1 is not allowed by the model")
            gamma1 = 0.0 if t1_ns is None else 1.0 / t1_ns
            if t2_ns is None:
                gamma_phi = 0.0  # literal reading of "null = no decoherence of that kind"
            else:
                gamma_phi = max(1.0 / t2_ns - 0.5 * gamma1, 0.0)  # clamp float noise at T2 = 2 T1
            if gamma1 > 0.0:
                c_ops.append(math.sqrt(gamma1) * self.b[q])
            if gamma_phi > 0.0:
                c_ops.append(math.sqrt(2.0 * gamma_phi) * self.num[q])
        return c_ops

    def f_ref(self, q: int) -> float:
        return float(self.qubits[q]["f_max_ghz"])

    def static_hamiltonian(self, flux: list[float]) -> qutip.Qobj:
        """H_0 in the frame, for the current (piecewise-constant) fluxes."""
        h = 0 * self.ident
        for q, qp in enumerate(self.qubits):
            f_max = float(qp["f_max_ghz"])
            alpha = float(qp["alpha_ghz"])
            f_q = flux_frequency_ghz(f_max, alpha, float(qp["asym"]), flux[q])
            delta_q = TWO_PI * (f_q - self.f_ref(q))
            h = h + delta_q * self.num[q]
            h = h + (TWO_PI * alpha / 2.0) * self.num[q] * (self.num[q] - self.ident)
        for i, j, zz_ghz in self.zz:
            h = h + TWO_PI * zz_ghz * self.num[i] * self.num[j]
        return h

    def cz_phase_unitary(self, a: int, b: int, theta: float) -> qutip.Qobj:
        """Diagonal unitary: e^{i theta} on every basis state with n_a = 1 and n_b = 1."""
        dim = self.n_levels**self.n
        diag = np.ones(dim, dtype=complex)
        for index in range(dim):
            levels = np.unravel_index(index, self.dims)  # C order: qubit 0 is the most significant
            if levels[a] == 1 and levels[b] == 1:
                diag[index] = np.exp(1j * theta)
        return qutip.Qobj(np.diag(diag), dims=[self.dims, self.dims])


# ---------------------------------------------------------------- evolution


def _evolve(
    chip: _Chip, rho: qutip.Qobj, hamiltonian, t0: float, t1: float, max_step: float | None
):
    options = dict(SOLVER_OPTIONS)
    if max_step is not None:
        options["max_step"] = max_step
    result = qutip.mesolve(hamiltonian, rho, [t0, t1], c_ops=chip.c_ops, options=options)
    out = result.final_state
    return 0.5 * (out + out.dag())  # remove solver-level anti-Hermitian noise


def _free(chip: _Chip, rho, flux, t0: float, duration: float):
    if duration <= 0.0:
        return rho
    h0 = chip.static_hamiltonian(flux)
    return _evolve(chip, rho, h0, t0, t0 + duration, max_step=None)


def _pulse(chip: _Chip, rho, flux, t_start: float, op: dict):
    q = int(op["qubit"])
    amplitude = float(op["amplitude"])
    frequency = float(op["frequency_ghz"])
    phase = float(op.get("phase_rad", 0.0))
    drag = float(op.get("drag", 0.0))
    duration = float(op["duration_ns"])
    k_q = float(chip.qubits[q]["drive_ghz_per_au"])
    delta = TWO_PI * (frequency - chip.f_ref(q))

    def drive(t: float) -> complex:
        """E(tau) e^{-i(delta t - phase)}, with t the ABSOLUTE time and tau = t - t_start."""
        tau = min(max(t - t_start, 0.0), duration)
        g, dg = envelope(tau, duration)
        e = TWO_PI * k_q * amplitude * (g + 1j * drag * dg)
        return e * np.exp(-1j * (delta * t - phase))

    def coeff_up(t):
        return drive(t)

    def coeff_down(t):
        return np.conj(drive(t))

    h0 = chip.static_hamiltonian(flux)
    bq = chip.b[q]
    hamiltonian = qutip.QobjEvo([h0, [0.5 * bq.dag(), coeff_up], [0.5 * bq, coeff_down]])
    max_step = min(PULSE_MAX_STEP_NS, duration / 50.0)
    return _evolve(chip, rho, hamiltonian, t_start, t_start + duration, max_step=max_step)


def reference_density_matrix(params: dict, operations: list[dict]) -> np.ndarray:
    """Final density matrix (3^N x 3^N, complex) in the frame of docs/physics_model.md §2."""
    chip = _Chip(params)
    ground = qutip.tensor(*[qutip.basis(chip.n_levels, 0) for _ in range(chip.n)])
    rho = qutip.ket2dm(ground)
    flux = [0.0] * chip.n
    t = 0.0

    for op in operations:
        kind = op["op"]
        if kind == "set_flux":
            flux[int(op["qubit"])] = float(op["flux"])
        elif kind == "idle":
            duration = float(op["duration_ns"])
            rho = _free(chip, rho, flux, t, duration)
            t += duration
        elif kind == "pulse":
            rho = _pulse(chip, rho, flux, t, op)
            t += float(op["duration_ns"])
        elif kind == "cz":
            a, b = (int(x) for x in op["qubits"])
            if a == b:
                raise ValueError("cz needs two distinct qubits")
            duration = op.get("duration_ns")
            duration = chip.nominal_cz_ns if duration is None else float(duration)
            rho = _free(chip, rho, flux, t, duration / 2.0)
            t += duration / 2.0
            if frozenset((a, b)) in chip.cz_pairs:
                u = chip.cz_phase_unitary(a, b, math.pi * duration / chip.nominal_cz_ns)
                rho = u * rho * u.dag()
            rho = _free(chip, rho, flux, t, duration / 2.0)
            t += duration / 2.0
        else:
            raise ValueError(f"unknown operation {kind!r}")

    return np.asarray(rho.full(), dtype=complex)
