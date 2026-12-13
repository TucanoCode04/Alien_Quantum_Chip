"""The physics backend as the platform sees it: loaded with SIMULATOR=physics (Notes §10–11).

ROLE IN THE PACKAGE
    platform (src/qhack/platform/state.py) imports PhysicsSimulator and PhysicsScorer from here.
    They implement the shared interfaces in src/qhack/contracts/simulator.py (Simulator / Scorer):

        POST /experiments, /experiments/quote ──▶ PhysicsSimulator.validate (structure only) and .run
        POST /calibration                     ──▶ PhysicsSimulator.calibration_report
        POST /submissions/task                ──▶ PhysicsScorer.score_task

    Inside: device.hidden ──▶ params.py ──▶ engine.py (ρ) ──▶ readout.py (IQ points) or the fidelity below.

RULES FROM THE PLATFORM SIDE (spec §8.4, SYNC.md)
    * validate must stay structural and fast: quotes are free and call it, so any physics in it would be a
      free oracle.
    * Error messages are shown to participants: they must never reveal hidden information.
    * Everything is deterministic given the rng the platform passes in; the scorer uses no randomness at all.
"""

import math

import numpy as np

from qhack.contracts import (
    CalibrationReport,
    DeviceConfig,
    Experiment,
    InvalidExperiment,
    MeasurementResult,
    TaskScore,
    TaskSubmission,
    validate_basic,
)

from .engine import ChipState, _envelope, run_operations
from .params import BaseParams
from .readout import sample_iq

CALIBRATION_REL_NOISE = 0.05  # a bought calibration reading is right to about ±5 % (Gaussian)
# one parsed BaseParams per loaded device object. The entry keeps the device itself: it stays alive, so its id() is
# never reused by a new device, and the identity check below catches it anyway (found by Filippo, 9 Dec: loading
# and freeing devices in a loop gave 27 of 400 new devices another's parameters).
_params_cache: dict[int, tuple[DeviceConfig, BaseParams]] = {}


def device_params(device: DeviceConfig) -> BaseParams:
    """Parse and check the device's hidden parameters once, then reuse them (cached per device object)."""
    hit = _params_cache.get(id(device))
    if hit is None or hit[0] is not device:
        p = BaseParams.model_validate(device.hidden)
        if p.n_qubits != device.public.n_qubits:
            raise ValueError("hidden and public qubit counts differ")
        hit = _params_cache[id(device)] = (device, p)
    return hit[1]


def _ops(operations) -> list[dict]:
    """API operation objects (pydantic) → plain dicts, the format the engine reads."""
    return [op.model_dump() for op in operations]


class PhysicsSimulator:
    """Runs experiments on the simulated chip (contracts.Simulator)."""

    def validate(self, device: DeviceConfig, exp: Experiment) -> None:
        """Reject structurally invalid experiments (bad qubit index, CZ on one qubit…). No physics here."""
        validate_basic(device, exp.measure, exp.operations)

    def run(
        self, device: DeviceConfig, exp: Experiment, rng: np.random.Generator
    ) -> MeasurementResult:
        """Simulate the circuit, then `shots` readouts of the measured qubits → raw IQ points."""
        params = device_params(device)
        state = run_operations(params, _ops(exp.operations))
        i_pts, q_pts = sample_iq(state.rho, params, list(exp.measure), exp.shots, rng)
        return MeasurementResult(qubits=list(exp.measure), i=i_pts.tolist(), q=q_pts.tolist())

    def calibration_report(
        self, device: DeviceConfig, parameter: str, rng: np.random.Generator
    ) -> CalibrationReport:
        """A paid, noisy reading of a standard parameter, e.g. "q0.t1_us" → T1 of qubit 0 ±5 %.

        Only names listed in the device's public `calibration_parameters` are allowed. The value is what a
        careful measurement at flux 0 would find (`measured_value`), not the raw hidden parameter: a report must
        agree with the team's own experiments, otherwise it looks like a bug."""
        if parameter not in device.public.calibration_parameters:
            raise InvalidExperiment(f"unknown calibration parameter {parameter!r}")
        label, _, field = parameter.partition(".")  # "q0.t1_us" → "q0", "t1_us"
        true, abs_noise = measured_value(device_params(device), int(label.removeprefix("q")), field)
        sigma = abs_noise if abs_noise is not None else abs(true) * CALIBRATION_REL_NOISE
        value = float(true + rng.normal(0.0, 1.0) * sigma) if math.isfinite(true) else true
        # The QUOTED uncertainty must not be computed from the true value: 0.05·|true| would give `true` back
        # exactly (security pass, 9 Dec). Relative noise is quoted on the reported value, absolute noise as is.
        quoted = abs_noise if abs_noise is not None else abs(value) * CALIBRATION_REL_NOISE
        return CalibrationReport(parameter=parameter, value=value, uncertainty=quoted)


CALIBRATION_FREQ_NOISE_GHZ = 0.0005  # frequencies: ±0.5 MHz (a relative 5 % would be 250 MHz)


def measured_value(params: BaseParams, q: int, field: str) -> tuple[float, float | None]:
    """(value, absolute noise or None for the relative CALIBRATION_REL_NOISE) of a standard parameter of qubit q,
    as measured at flux 0 with every other qubit in |0> (Notes §11):
      t1_us     1/(Γ1 + γ_TLS(f01)): the T1 a decay curve finds (a TLS defect's tail included)
      t2_us     the Ramsey T2: 1/T2 = 1/(2 T1_eff) + γ_φ (the pure dephasing of the hidden T2)
      freq_ghz  the 0→1 line spectroscopy finds: f_max + the far-exchange shift
      alpha_ghz the anharmonicity
    Unknown fields raise (the platform only allows names listed in the public device file)."""
    qp = params.qubits[q]
    if field == "freq_ghz":
        return qp.f_max_ghz + ChipState(params).shift[q] / (2 * math.pi), CALIBRATION_FREQ_NOISE_GHZ
    if field == "alpha_ghz":
        return qp.alpha_ghz, CALIBRATION_FREQ_NOISE_GHZ
    gamma1 = (qp.gamma1 or 0.0) + (qp.tls.gamma(qp.f_max_ghz) if qp.tls is not None else 0.0)
    if field == "t1_us":
        return (1 / gamma1 / 1e3 if gamma1 else math.inf), None
    if field == "t2_us":
        rate = gamma1 / 2 + (qp.gamma_phi or 0.0)
        return (1 / rate / 1e3 if rate else math.inf), None
    raise InvalidExperiment("unknown calibration parameter")


def ghz_fidelity(rho: np.ndarray, params: BaseParams) -> float:
    """Fidelity with the GHZ state (|0…0> + e^{iφ}|1…1>)/√2, maximised over the relative phase φ (Notes §11).

    With a = |0…0>, b = |1…1>:  <ψφ|ρ|ψφ> = ½(ρ_aa + ρ_bb) + Re(e^{iφ} ρ_ab), maximal = ½(ρ_aa + ρ_bb) + |ρ_ab|.
    Any φ is accepted because the frame the phase refers to is hidden (spec §7.1)."""
    a = 0
    b = sum(params.n_levels**k for k in range(params.n_qubits))  # basis index of |1…1>
    f = 0.5 * np.real(rho[a, a] + rho[b, b]) + abs(rho[a, b])
    return float(np.clip(f, 0.0, 1.0))


def w_fidelity(rho: np.ndarray, params: BaseParams) -> float:
    """Fidelity with the W state Σ_k e^{iφ_k}|0…1_k…0>/√n, maximised over the local phases φ_k (Notes §11).

    Any local phases are accepted, for the same reason as GHZ's relative phase: each qubit's frame is hidden, and
    a team can't tell a local Z rotation from a frame. With M the n×n block of ρ on the single-excitation states,
    F(φ) = v†Mv/n with v_k = e^{iφ_k}. Maximised by coordinate ascent (each step sets φ_k to the phase of
    Σ_{l≠k} M_kl v_l, which never lowers F), from the phases of M's top eigenvector. Deterministic."""
    n, levels = params.n_qubits, params.n_levels
    idx = [
        levels ** (n - 1 - k) for k in range(n)
    ]  # basis index of |0…1_k…0> (qubit 0 most significant)
    m = rho[np.ix_(idx, idx)]
    m = 0.5 * (m + m.conj().T)
    _, vecs = np.linalg.eigh(m)
    v = np.exp(1j * np.angle(vecs[:, -1]))
    for _ in range(100):
        old = v.copy()
        for k in range(n):
            s = m[k] @ v - m[k, k] * v[k]
            if abs(s) > 1e-15:
                v[k] = s / abs(s)
        if np.max(np.abs(v - old)) < 1e-12:
            break
    f = float(np.real(v.conj() @ m @ v)) / n
    return float(np.clip(f, 0.0, 1.0))


TASKS = ("ghz", "w")  # task ids: f"{kind}{n_qubits}", e.g. ghz5 and w5 on a 5-qubit chip


def _task_kind(task_id: str, params: BaseParams) -> str:
    for kind in TASKS:
        if task_id == f"{kind}{params.n_qubits}":
            return kind
    raise InvalidExperiment(f"unknown task {task_id!r}")


def task_fidelity(task_id: str, params: BaseParams, operations: list[dict]) -> float:
    """Fidelity F of the state a circuit prepares, for a task: GHZ or W on all qubits."""
    kind = _task_kind(task_id, params)
    rho = run_operations(params, operations).rho
    return ghz_fidelity(rho, params) if kind == "ghz" else w_fidelity(rho, params)


TEXTBOOK_PULSE_NS = 40.0


def _spanning_tree(params: BaseParams) -> tuple[int, list[tuple[int, int]]]:
    """Breadth-first spanning tree of the coupled pairs, from the first pair's first qubit: (root, [(parent,
    child), …] in visiting order)."""
    pairs = [tuple(pr) for pr in params.cz_pairs]
    root = pairs[0][0] if pairs else 0
    seen, queue, edges = {root}, [root], []
    while queue:
        a = queue.pop(0)
        for x, y in pairs:
            b = y if x == a else x if y == a else None
            if b is not None and b not in seen:
                seen.add(b)
                queue.append(b)
                edges.append((a, b))
    return root, edges


def textbook_circuit(task_id: str, params: BaseParams) -> list[dict]:
    """The obvious textbook circuit for a task, as a team that ignores the hidden laws would write it (spec §7.1).

    It knows everything a careful team measures with textbook experiments, perfectly: every qubit's frequency at
    flux 0 (spectroscopy sees the dressed one, f_max + the far-exchange shift), the amplitude of a 40 ns pulse
    for any angle (Rabi on each qubit alone, from |0>), the coupled pairs and the nominal CZ. It knows nothing
    else: no blockade, no memory, no anomaly, no flux tricks. Both circuits follow a breadth-first spanning tree of
    the coupled pairs (`_spanning_tree`). No DRAG (40 ns pulses barely leak), no phase corrections.
    - GHZ: Y/2 on every qubit (|+>), then for each tree edge CZ(parent, child) followed by −Y/2 on the child: each
      step a CNOT parent → child.
    - W: X on the root, then for each tree edge the standard "split" step: CRy(2θ) parent → child, with
      sin²θ = (qubits in the child's subtree) / (qubits still waiting on the parent's amplitude), as
      CZ · Ry_child(−θ) · CZ · Ry_child(θ); then CNOT child → parent, as Ry_parent(π/2) · CZ · Ry_parent(−π/2)
      (a −X up to a Z on the child: a local phase, which W accepts). Three CZs per edge.
    Its fidelity is F_base (with the empty circuit as a floor): `textbook_fidelity`."""
    kind = _task_kind(task_id, params)
    state = ChipState(params)
    tau = (np.arange(4000) + 0.5) / 4000 * TEXTBOOK_PULSE_NS
    area = float(np.mean(_envelope(tau, TEXTBOOK_PULSE_NS)[0]))  # ∫g dt / T

    def rot(q: int, angle: float, phase: float) -> dict:
        """A 40 ns pulse rotating qubit q by `angle` about the axis at `phase` (0 = X, π/2 = Y)."""
        qp = params.qubits[q]
        # rotation angle θ = 2π · K · amp · ∫g dt
        amp = angle / (2 * math.pi * qp.drive_ghz_per_au * area * TEXTBOOK_PULSE_NS)
        f = qp.f_max_ghz + state.shift[q] / (2 * math.pi)  # the dressed line spectroscopy finds
        return {"op": "pulse", "qubit": q, "amplitude": amp, "frequency_ghz": f,
                "duration_ns": TEXTBOOK_PULSE_NS, "phase_rad": phase, "drag": 0.0}  # fmt: skip

    def ry(q: int, angle: float) -> dict:
        return rot(q, abs(angle), math.pi / 2 if angle >= 0 else -math.pi / 2)

    def cz(a: int, b: int) -> dict:
        return {"op": "cz", "qubits": [a, b], "duration_ns": params.nominal_cz_ns}

    root, edges = _spanning_tree(params)
    if kind == "ghz":
        ops = [ry(q, math.pi / 2) for q in range(params.n_qubits)]
        for a, b in edges:
            ops += [cz(a, b), ry(b, -math.pi / 2)]
        return ops
    children: dict[int, list[int]] = {}
    for a, b in edges:
        children.setdefault(a, []).append(b)

    def size(q: int) -> int:
        return 1 + sum(size(c) for c in children.get(q, []))

    waiting = {root: params.n_qubits}  # qubits whose share still sits on this qubit's amplitude
    ops = [rot(root, math.pi, 0.0)]
    for a, b in edges:
        s = size(b)
        theta = math.asin(math.sqrt(s / waiting[a]))
        waiting[a] -= s
        waiting[b] = s
        ops += [cz(a, b), ry(b, -theta), cz(a, b), ry(b, theta)]  # CRy(2θ) a → b
        ops += [ry(a, math.pi / 2), cz(a, b), ry(a, -math.pi / 2)]  # CNOT b → a
    return ops


def textbook_fidelity(task_id: str, params: BaseParams) -> float:
    """F_base before the floor: the fidelity of `textbook_circuit`. Write it into the device YAML (`tasks:`)."""
    return task_fidelity(task_id, params, textbook_circuit(task_id, params))


class PhysicsScorer:
    """Scores task submissions on the true model (contracts.Scorer)."""

    def score_task(self, device: DeviceConfig, sub: TaskSubmission) -> TaskScore:
        """F of the submitted circuit and F' = max(0, (F − F_base)/(1 − F_base)) (spec §7.1).

        F_base = max(F of the hidden textbook circuit [from the YAML `tasks:` section],
                     F of the empty circuit [0.5 for GHZ]): doing nothing never earns points.
        Only F' is shown to teams. Deterministic: same submission → same score."""
        params = device_params(device)
        fidelity = task_fidelity(sub.task_id, params, _ops(sub.operations))
        f_textbook = float(
            (device.hidden.get("tasks", {}).get(sub.task_id) or {}).get("f_base", 0.0)
        )
        f_base = max(f_textbook, task_fidelity(sub.task_id, params, []))
        # f_base 1.0 (a broken device file) would divide by zero: then nothing can beat it, F' = 0
        score = max(0.0, (fidelity - f_base) / (1 - f_base)) if f_base < 1.0 else 0.0
        return TaskScore(fidelity=fidelity, score=score)
