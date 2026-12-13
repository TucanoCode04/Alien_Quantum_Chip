"""The playground's computations, all on top of the REAL simulator (src/qhack/physics).

ROLE
    tools/playground/server.py (local web server) ──▶ analysis.py ──▶ qhack.physics.engine / readout / simulator
    Nothing here is used by the challenge server: it is a development tool to see and check the physics.

WHAT IS COMPUTED
    * simulate:  a circuit → populations, Bloch vectors, joint states, IQ clouds, GHZ fidelity, timeline, waveforms
    * pulse_lab: one pulse → envelope, DRAG quadrature, lab-frame wave, spectrum vs the qubit's transitions,
                 and the trajectory of the target qubit WHILE the pulse acts
    * sweep:     standard calibration experiments (Rabi, spectroscopy, Ramsey, T1, echo, DRAG, CZ phase) and
                 the M3 ones (blockade spectroscopy, exchange swap), with the textbook curve overlaid
    * flux_map:  2D spectroscopy, drive frequency × flux, with the analytic f(φ) overlaid
    * readout:   IQ clouds per level, SNR, assignment matrix, and an illustration of the readout signal
    * chip_info: levels and tuning curves of every qubit (the "map" of the chip) + the couplings at a flux
                 (exchange: near transitions, dispersive ZZ; blockade; conditional collisions)
Physics references: docs/physics_notes.pdf ("Notes §N").
"""

import math
import time

import numpy as np
from scipy.optimize import brentq

from qhack.contracts import Experiment
from qhack.physics.couplings import pair_energies, split_exchange
from qhack.physics.engine import TWO_PI, ChipState, _envelope, run_operations
from qhack.physics.params import BaseParams
from qhack.physics.readout import sample_iq
from qhack.physics.simulator import ghz_fidelity, measured_value, textbook_circuit

# ---------------------------------------------------------------- helpers


def parse_params(hidden: dict) -> BaseParams:
    """The hidden dict (as edited in the browser) → checked BaseParams. Raises ValueError on bad input."""
    return BaseParams.model_validate(hidden)


def checked_ops(
    operations: list[dict], measure: list[int], shots: int
) -> tuple[list[dict], Experiment]:
    """Validate operations with the SAME contract the API uses (fills defaults like drag = 0)."""
    exp = Experiment.model_validate({"operations": operations, "measure": measure, "shots": shots})
    return [op.model_dump() for op in exp.operations], exp


def reduced(rho: np.ndarray, p: BaseParams, q: int) -> np.ndarray:
    """Reduced density matrix of qubit q (3×3): trace out every other qubit."""
    n, lv = p.n_qubits, p.n_levels
    r = np.moveaxis(rho.reshape((lv,) * (2 * n)), (q, n + q), (0, 1))
    r = r.reshape(lv, lv, lv ** (n - 1), lv ** (n - 1))
    return np.einsum("abii->ab", r)


def bloch(r: np.ndarray) -> list[float]:
    """Bloch vector of the 0–1 subspace of a reduced density matrix: x = 2Re ρ01, y = −2Im ρ01, z = ρ00 − ρ11.
    Leakage to |2> makes the vector shorter."""
    return [float(2 * r[0, 1].real), float(-2 * r[0, 1].imag), float((r[0, 0] - r[1, 1]).real)]


def summarize(rho: np.ndarray, p: BaseParams) -> dict:
    """Everything worth showing about a final state."""
    n, lv = p.n_qubits, p.n_levels
    qubits = []
    for q in range(n):
        r = reduced(rho, p, q)
        qubits.append(
            {
                "pops": [float(r[i, i].real) for i in range(lv)],
                "bloch": bloch(r),
                "purity": float(np.real(np.trace(r @ r))),
            }
        )
    probs = np.real(np.diag(rho))
    top = np.argsort(probs)[::-1][:12]
    joint = [
        {"state": "".join(str(d) for d in np.unravel_index(i, (lv,) * n)), "p": float(probs[i])}
        for i in top
        if probs[i] > 1e-4
    ]
    return {
        "qubits": qubits,
        "joint": joint,
        "purity": float(np.real(np.vdot(rho, rho))),  # Tr ρ² (1 = pure)
        "trace": float(np.real(np.trace(rho))),
        "ghz_fidelity": ghz_fidelity(rho, p),
        "leakage": float(sum(qb["pops"][2] for qb in qubits)) if lv == 3 else 0.0,
    }


def waveform(op: dict, p: BaseParams, points: int = 400) -> dict:
    """The drive of one pulse (Notes §5): envelope I (∝ g), quadrature Q (∝ drag·ġ), Rabi rate, spectrum."""
    T = float(op["duration_ns"])
    q = p.qubits[op["qubit"]]
    tau = np.linspace(0, T, points)
    g, gdot = _envelope(tau, T)
    amp, drag = op["amplitude"], op.get("drag", 0.0)
    rabi_mhz = 1e3 * q.drive_ghz_per_au * amp * g  # instantaneous Rabi frequency Ω/2π
    # lab-frame wave, shown at a 150 MHz "intermediate frequency" so it is visible (the real one is ~5 GHz)
    f_if = 0.15
    phase = op.get("phase_rad", 0.0)
    env = amp * (g + 1j * drag * gdot)
    lab = np.real(env * np.exp(-1j * (2 * math.pi * f_if * tau - phase)))
    # spectrum of the complex envelope, relative to the drive frequency (zero-padded FFT)
    n_fft = 8192
    dt = tau[1] - tau[0]
    spec = np.abs(np.fft.fftshift(np.fft.fft(env, n_fft))) * dt
    freqs_mhz = 1e3 * np.fft.fftshift(np.fft.fftfreq(n_fft, dt))
    keep = np.abs(freqs_mhz) <= 600
    f01 = q.f_max_ghz  # the flux at the pulse is shown by the caller when relevant
    return {
        "t": tau.tolist(),
        "i": (amp * g).tolist(),
        "q": (amp * drag * gdot).tolist(),
        "rabi_mhz": rabi_mhz.tolist(),
        "lab": lab.tolist(),
        "spec_f_mhz": freqs_mhz[keep].tolist(),
        "spec": (spec[keep] / max(spec.max(), 1e-12)).tolist(),
        "f01_rel_mhz": 1e3 * (f01 - op["frequency_ghz"]),
        "f12_rel_mhz": 1e3 * (f01 + q.alpha_ghz - op["frequency_ghz"]),
        "area_rad": float(2 * math.pi * q.drive_ghz_per_au * amp * np.trapezoid(g, tau)),
    }


def timeline(ops: list[dict], p: BaseParams) -> list[dict]:
    """Start/end time of every operation (for the circuit timeline)."""
    t, out = 0.0, []
    for k, op in enumerate(ops):
        if op["op"] == "set_flux":
            dur = 0.0
        elif op["op"] == "cz":
            dur = op.get("duration_ns") or p.nominal_cz_ns
        else:
            dur = float(op["duration_ns"])
        qubits = op["qubits"] if op["op"] == "cz" else ([op["qubit"]] if "qubit" in op else [])
        out.append({"k": k, "op": op["op"], "qubits": list(qubits), "t0": t, "t1": t + dur})
        t += dur
    return out


# ---------------------------------------------------------------- endpoints' logic


def simulate(
    hidden: dict, operations: list[dict], measure: list[int], shots: int, seed: int
) -> dict:
    """Run a circuit on the full chip; return the summary, IQ points (if measuring) and helpers to draw."""
    p = parse_params(hidden)
    ops, exp = checked_ops(operations, measure or [0], max(shots, 1))
    t0 = time.perf_counter()
    state = run_operations(p, ops)
    elapsed = time.perf_counter() - t0
    out = summarize(state.rho, p)
    out["elapsed_s"] = elapsed
    out["duration_ns"] = state.t
    out["timeline"] = timeline(ops, p)
    out["waveforms"] = [waveform(op, p, 200) for op in ops if op["op"] == "pulse"][:12]
    if measure:
        rng = np.random.default_rng(seed)
        i_pts, q_pts = sample_iq(state.rho, p, list(exp.measure), exp.shots, rng)
        iq = []
        for row, q in enumerate(exp.measure):
            centers = np.array(p.qubits[q].readout.centers)
            pts = np.stack([i_pts[row], q_pts[row]], axis=1)
            assigned = np.argmin(((pts[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
            iq.append(
                {
                    "qubit": q,
                    "i": i_pts[row].tolist(),
                    "q": q_pts[row].tolist(),
                    "centers": centers.tolist(),
                    "counts": np.bincount(assigned, minlength=3).tolist(),
                }
            )
        out["iq"] = iq
    return out


def pulse_lab(hidden: dict, pre: list[dict], pulse: dict, every_ns: float = 0.4) -> dict:
    """One pulse in detail: its waveform and spectrum, and the target qubit's trajectory during it
    (populations and Bloch vector vs time). The trajectory ignores decoherence DURING the pulse (it is
    tiny over tens of ns); the state before the pulse includes everything (`pre` operations)."""
    p = parse_params(hidden)
    ops, _ = checked_ops([*pre, pulse], [0], 1)
    *pre_ops, op = ops
    state = run_operations(p, pre_ops)
    k = op["qubit"]
    flux_f01 = p.qubits[k].frequency_ghz(state.flux[k])
    every = max(1, round(every_ns / 0.2))
    traj = {"t": [0.0], "pops": [], "bloch": []}
    r0 = reduced(state.rho, p, k)
    traj["pops"].append([float(r0[i, i].real) for i in range(p.n_levels)])
    traj["bloch"].append(bloch(r0))
    rho_start = state.rho.copy()
    for tau, u in state.pulse_trajectory(op, every=every):
        state.rho = rho_start.copy()
        state.apply_blocks(state.pulse_active, u)
        r = reduced(state.rho, p, k)
        traj["t"].append(float(tau))
        traj["pops"].append([float(r[i, i].real) for i in range(p.n_levels)])
        traj["bloch"].append(bloch(r))
    wf = waveform(op, p)
    # transitions at the CURRENT flux of the qubit (flux may have been changed by `pre`)
    wf["f01_rel_mhz"] = 1e3 * (flux_f01 - op["frequency_ghz"])
    wf["f12_rel_mhz"] = 1e3 * (flux_f01 + p.qubits[k].alpha_ghz - op["frequency_ghz"])
    return {"waveform": wf, "trajectory": traj, "f01_ghz": flux_f01}


def _isolated(p: BaseParams, qubits: list[int]) -> BaseParams:
    """A sub-chip with only `qubits` (relabelled 0, 1, …), keeping the couplings among them (CZ pairs, ZZ,
    blockade, exchange). Fast sweeps."""
    idx = {q: i for i, q in enumerate(qubits)}
    d = p.model_dump()
    d["qubits"] = [d["qubits"][q] for q in qubits]
    d["cz_pairs"] = [[idx[a], idx[b]] for a, b in p.cz_pairs if a in idx and b in idx]
    for key in ("zz", "blockade", "exchange"):
        d[key] = [[idx[a], idx[b], z] for a, b, z in getattr(p, key) if a in idx and b in idx]
    mem = p.memory
    d["memory"] = {**mem.model_dump(), "host": idx[mem.host]} if mem and mem.host in idx else None
    return BaseParams.model_validate(d)


def pi_amplitude(q, duration: float, angle: float = math.pi) -> float:
    """Amplitude of a resonant rotation by `angle` with a Gaussian of this duration (Notes §5)."""
    tau = np.linspace(0, duration, 4001)
    g, _ = _envelope(tau, duration)
    return angle / (2 * math.pi * q.drive_ghz_per_au * np.trapezoid(g, tau))


def sweep(hidden: dict, kind: str, qubit: int, values: list[float], s: dict, isolate: bool) -> dict:
    """A standard experiment swept over `values`; returns the target's populations and a textbook curve.

    kinds: rabi_amp, rabi_duration, spectroscopy, ramsey, t1, echo, drag, cz_phase, blockade, swap,
    memory (x = number of identical pulses), memory_fade (x = wait after pumping the hidden mode),
    t1_vs_freq (x = frequency the qubit is tuned to; P1 after π + 1 µs: the TLS defect's dip).
    `s` (settings): freq (GHz, default f_max), amp, duration (ns), detuning_mhz (Ramsey; swap: offset from
    resonance), control (the second qubit of cz_phase / blockade / swap)."""
    full = parse_params(hidden)
    control = int(s.get("control", (qubit + 1) % full.n_qubits))
    two = kind in ("cz_phase", "blockade", "swap")
    keep = sorted({qubit, control}) if two else [qubit]
    p = _isolated(full, keep) if isolate else full
    tq = keep.index(qubit) if isolate else qubit
    cq = (keep.index(control) if isolate else control) if two else tq
    qp = p.qubits[tq]
    freq = float(s.get("freq") or qp.f_max_ghz)
    dur = float(s.get("duration") or 40.0)
    amp_pi = pi_amplitude(qp, dur)
    amp = float(s.get("amp") or amp_pi)
    det = float(s.get("detuning_mhz") or 0.0) * 1e-3

    def pulse(a=amp, f=freq, d=dur, ph=0.0, drag=0.0, q=tq):
        return {
            "op": "pulse",
            "qubit": q,
            "amplitude": a,
            "frequency_ghz": f,
            "duration_ns": d,
            "phase_rad": ph,
            "drag": drag,
        }

    def idle(t):
        return [{"op": "idle", "duration_ns": float(t)}] if t > 0 else []

    half = amp_pi / 2
    ops_for = {
        "rabi_amp": lambda v: [pulse(a=v)],
        "rabi_duration": lambda v: [pulse(d=v)],
        "spectroscopy": lambda v: [pulse(f=v)],
        "ramsey": lambda v: [
            pulse(a=half, f=qp.f_max_ghz + det),
            *idle(v),
            pulse(a=half, f=qp.f_max_ghz + det),
        ],
        "t1": lambda v: [pulse(a=amp_pi), *idle(v)],
        "echo": lambda v: [
            pulse(a=half),
            *idle(v / 2),
            pulse(a=amp_pi),
            *idle(v / 2),
            pulse(a=half),
        ],
        "drag": lambda v: [pulse(a=amp_pi, drag=v)],
        "cz_phase": None,
        "blockade": None,
        "swap": None,
        "memory": None,
        "memory_fade": None,
        "t1_vs_freq": None,
    }
    if kind not in ops_for:
        raise ValueError(f"unknown sweep {kind!r}")
    curves = {"p0": [], "p1": [], "p2": []}
    extra = {}
    t0 = time.perf_counter()
    if kind == "cz_phase":
        # Ramsey on the target with the control in |0> or |1>: the fringe shift = conditional phase
        amp_c = pi_amplitude(p.qubits[cq], dur)
        for ctrl in (0, 1):
            ys = []
            for v in values:
                ops = [pulse(a=amp_c, f=p.qubits[cq].f_max_ghz, q=cq)] if ctrl else []
                ops += [pulse(a=half), {"op": "cz", "qubits": [cq, tq], "duration_ns": float(v)}]
                ops += [pulse(a=half, ph=math.pi / 2)]
                r = reduced(run_operations(p, ops).rho, p, tq)
                ys.append(float(r[1, 1].real))
            extra[f"control_{ctrl}"] = ys
    elif kind == "blockade":
        # spectroscopy of the target with the control in |0> or |1>: a blockade pair moves the line by χ
        amp_c = pi_amplitude(p.qubits[cq], dur)
        for ctrl in (0, 1):
            ys = []
            for v in values:
                ops = [pulse(a=amp_c, f=p.qubits[cq].f_max_ghz, q=cq)] if ctrl else []
                r = reduced(run_operations(p, ops + [pulse(f=v)]).rho, p, tq)
                ys.append(float(r[1, 1].real))
            extra[f"control_{ctrl}"] = ys
        chi = {(a, b): c for a, b, c in p.blockade}
        extra["chi_ghz"] = chi.get((tq, cq), chi.get((cq, tq), 0.0))
    elif kind == "swap":
        extra.update(_swap(p, tq, cq, values, det, pulse))
    elif kind == "t1_vs_freq":
        extra.update(_t1_vs_freq(p, tq, values, pulse, amp_pi))
    elif kind in ("memory", "memory_fade"):
        extra.update(_memory(p, tq, kind, values, pulse, half, dur))
    else:
        for v in values:
            r = reduced(run_operations(p, ops_for[kind](v)).rho, p, tq)
            for i, key in enumerate(("p0", "p1", "p2")[: p.n_levels]):
                curves[key].append(float(r[i, i].real))
    theory = _theory(kind, values, qp, freq, dur, amp, det)
    return {
        "x": values,
        **curves,
        **extra,
        "theory": theory,
        "amp_pi": amp_pi,
        "elapsed_s": time.perf_counter() - t0,
    }


T1_PROBE_NS = 1000.0


def _t1_vs_freq(p: BaseParams, tq: int, values, pulse, amp_pi: float) -> dict:
    """TLS defect view (Notes §15.1): tune the qubit to each frequency v (flux found numerically), π-pulse at v,
    wait 1 µs, tune back, read P1. Theory: exp(−1 µs·(γ1 + γ_tls(v))). Frequencies above f_max are unreachable."""
    qp = p.qubits[tq]
    p1, theory = [], []
    for v in values:
        if v > qp.f_max_ghz or v < qp.frequency_ghz(0.5):
            p1.append(None)
            theory.append(None)
            continue
        flux = (
            0.0
            if v >= qp.f_max_ghz - 1e-9
            else brentq(lambda x, v=v: qp.frequency_ghz(x) - v, 0.0, 0.5)
        )
        ops = [
            {"op": "set_flux", "qubit": tq, "flux": flux},
            pulse(a=amp_pi, f=v),
            {"op": "idle", "duration_ns": T1_PROBE_NS},
            {"op": "set_flux", "qubit": tq, "flux": 0.0},
        ]
        p1.append(float(reduced(run_operations(p, ops).rho, p, tq)[1, 1].real))
        rate = qp.gamma1 + (qp.tls.gamma(v) if qp.tls else 0.0)
        theory.append(math.exp(-rate * (T1_PROBE_NS + 20.0)))  # + half the π-pulse
    return {"t1_p1": p1, "t1_theory": theory, "tls": qp.tls.model_dump() if qp.tls else None}


def _memory(p: BaseParams, tq: int, kind: str, values, pulse, half: float, dur: float) -> dict:
    """The memory law (Notes §14.2), two views. Each is also run on the same chip WITHOUT the memory mode
    (`no_memory`), so the difference is the law.

    memory:      k identical pulses (the `amp` setting; blank = π) on the target, k = the x values (rounded).
                 Without memory P1 = sin²(kθ/2); with it, later pulses see the host shifted by χ_g in the
                 branch where the hidden mode is excited.
    memory_fade: pump the mode with 2 strong pulses 500 MHz off the qubit's line (any frequency pumps it; the
                 qubit stays in |0>), wait v ns, then a resonant Ramsey (π/2 – 40 ns – π/2): the shift fades
                 with the mode's T1, towards `probe_only` (the Ramsey alone: its own pulses pump the mode too)."""
    p_off = BaseParams.model_validate({**p.model_dump(), "memory": None})
    f = p.qubits[tq].f_max_ghz

    def ops(v):
        if kind == "memory":
            return [pulse()] * round(v)
        pump = [pulse(a=1.0, f=f + 0.5, d=100.0)] * 2
        probe = [pulse(a=half, f=f), {"op": "idle", "duration_ns": 40.0}, pulse(a=half, f=f)]
        return pump + ([{"op": "idle", "duration_ns": float(v)}] if v > 0 else []) + probe

    out = {"with_memory": [], "no_memory": []}
    for v in values:
        for key, pp in (("with_memory", p), ("no_memory", p_off)):
            out[key].append(float(reduced(run_operations(pp, ops(v)).rho, pp, tq)[1, 1].real))
    if (
        kind == "memory_fade"
    ):  # the asymptote: the probe alone (its own pulses also pump the mode, a little)
        probe = ops(0.0)[2:]
        out["probe_only"] = float(reduced(run_operations(p, probe).rho, p, tq)[1, 1].real)
    mem = p.memory
    out["memory"] = mem.model_dump() if mem and mem.host == tq else None
    return out


def _swap(p: BaseParams, tq: int, cq: int, values, det: float, pulse) -> dict:
    """Exchange swap: excite the target, tune the HIGHER of the two qubits down to the other's frequency
    (+ det GHz), wait, read both. On an exchange pair the excitation moves back and forth (Notes §7.1, case 1):
    P_c(t) = J²/(J² + (δ/2)²) · sin²(√(J² + (δ/2)²) t), J and δ in rad/ns."""
    qa, qc = p.qubits[tq], p.qubits[cq]
    mover, other = (tq, cq) if qa.f_max_ghz >= qc.f_max_ghz else (cq, tq)
    target_f = p.qubits[other].f_max_ghz + det
    qm = p.qubits[mover]
    if not qm.frequency_ghz(0.5) <= target_f <= qm.f_max_ghz:
        raise ValueError(
            f"q{mover} cannot be tuned to {target_f:.4f} GHz (flux only lowers the frequency)"
        )
    fl = brentq(lambda x: qm.frequency_ghz(x) - target_f, 0.0, 0.5)
    amp_t = pi_amplitude(qa, 40.0)
    pt, pc = [], []
    for v in values:
        ops = [
            pulse(a=amp_t, f=qa.f_max_ghz, d=40.0, q=tq),
            {"op": "set_flux", "qubit": mover, "flux": fl},
        ]
        ops += [{"op": "idle", "duration_ns": float(v)}] if v > 0 else []
        ops += [{"op": "set_flux", "qubit": mover, "flux": 0.0}]
        rho = run_operations(p, ops).rho
        pt.append(float(reduced(rho, p, tq)[1, 1].real))
        pc.append(float(reduced(rho, p, cq)[1, 1].real))
    j = {(a, b): x for a, b, x in p.exchange}
    j_ghz = j.get((tq, cq), j.get((cq, tq), 0.0))
    jr, dr = TWO_PI * j_ghz, TWO_PI * det
    gen = math.sqrt(jr**2 + (dr / 2) ** 2)
    x = np.asarray(values, dtype=float)
    theory = (jr**2 / gen**2 * np.sin(gen * x) ** 2).tolist() if gen else [0.0] * len(x)
    return {
        "target_p1": pt,
        "control_p1": pc,
        "swap_theory": theory,
        "j_ghz": j_ghz,
        "mover": mover,
        "flux": fl,
    }


def couplings_info(p: BaseParams, flux: list[float]) -> list[dict]:
    """Per exchange pair at this flux: J, the dispersive shifts and ZZ, the gap of every transition (for the
    spectators in |0>, and the smallest over spectator states 0/1) and which ones the engine keeps exactly."""
    st = ChipState(p)
    for q, fl in enumerate(flux):
        st.apply({"op": "set_flux", "qubit": q, "flux": float(fl)})
    near = {(a, b): m for a, b, m in st.near}
    lv = p.n_levels
    out = []
    for a, b, j in p.exchange:
        qa, qb = p.qubits[a], p.qubits[b]
        fa, fb = qa.frequency_ghz(flux[a]), qb.frequency_ghz(flux[b])
        pair = split_exchange(fa, fb, qa.alpha_ghz, qb.alpha_ghz, j, p.exchange_cut, lv)
        spect = [q for q in range(p.n_qubits) if q not in (a, b) and (st.chi[a, q] or st.chi[b, q])]
        cfg = np.indices((2,) * len(spect)).reshape(len(spect), 2 ** len(spect))
        transitions = []
        for xa in range(lv - 1):
            for xb in range(1, lv):
                gaps = []
                for c in cfg.T:
                    oa = sum(st.chi[a, q] * x for q, x in zip(spect, c, strict=True)) / TWO_PI
                    ob = sum(st.chi[b, q] * x for q, x in zip(spect, c, strict=True)) / TWO_PI
                    e = pair_energies(fa + oa, fb + ob, qa.alpha_ghz, qb.alpha_ghz, lv)
                    gaps.append(abs(e[xa, xb] - e[xa + 1, xb - 1]) / TWO_PI * 1e3)
                m, n = xa * lv + xb, (xa + 1) * lv + (xb - 1)
                transitions.append(
                    {
                        "name": f"|{xa}{xb}>↔|{xa + 1}{xb - 1}>",
                        "gap_mhz": gaps[0],
                        "min_gap_mhz": min(gaps),
                        "near": bool((a, b) in near and near[(a, b)][m, n] != 0),
                    }
                )
        out.append(
            {
                "pair": [a, b],
                "j_mhz": j * 1e3,
                "cut_mhz": p.exchange_cut * j * 1e3,
                "shift_a_khz": pair.s_a / TWO_PI * 1e6,
                "shift_b_khz": pair.s_b / TWO_PI * 1e6,
                "zz_khz": pair.zeta / TWO_PI * 1e6,
                "spectators": spect,
                "transitions": transitions,
            }
        )
    return out


def _theory(kind, values, qp, freq, dur, amp, det) -> dict | None:
    """Textbook two-level predictions to overlay (Notes §5, §8). Deviations = |2>, decoherence, detuning…"""
    x = np.array(values, dtype=float)
    t1 = (qp.t1_us or math.inf) * 1e3
    t2 = (qp.t2_us or math.inf) * 1e3
    tau = np.linspace(0, dur, 4001)
    g, _ = _envelope(tau, dur)
    area = np.trapezoid(g, tau)
    k = 2 * math.pi * qp.drive_ghz_per_au
    if kind == "rabi_amp":
        return {"label": "sin²(θ/2), θ = 2πK·A·∫g", "p1": (np.sin(k * x * area / 2) ** 2).tolist()}
    if kind == "rabi_duration":
        return {
            "label": "sin²(θ/2), θ ∝ duration",
            "p1": (np.sin(k * amp * 0.5353 * x / 2) ** 2).tolist(),
        }
    if kind == "t1":
        return {"label": "exp(−t/T1)", "p1": np.exp(-(x + dur / 2) / t1).tolist()}
    if kind == "ramsey":
        env = np.exp(-x / t2)
        return {
            "label": "½[1 + e^(−t/T2)·cos(2π·δ·t)] (envelope)",
            "p1": (0.5 * (1 + env * np.cos(2 * math.pi * det * x))).tolist(),
        }
    if kind == "echo":
        return {"label": "½[1 + e^(−t/T2)]", "p1": (0.5 * (1 + np.exp(-x / t2))).tolist()}
    if kind == "spectroscopy":
        # weak-drive Lorentzian-free estimate: Rabi formula with detuning, same pulse area
        theta = k * amp * area
        d = 2 * math.pi * (x - qp.f_max_ghz)
        omega_eff = theta / dur
        gen = np.sqrt(omega_eff**2 + d**2)
        return {
            "label": "Rabi formula, square-pulse equivalent",
            "p1": ((omega_eff / gen) ** 2 * np.sin(gen * dur / 2) ** 2).tolist(),
        }
    return None


def flux_map(
    hidden: dict, qubit: int, fluxes: list[float], freqs: list[float], amp: float, duration: float
) -> dict:
    """2D spectroscopy: P(excited) after one pulse from |0>, vs flux and drive frequency, on the isolated qubit.

    Fast path: for one qubit, every drive frequency is just another 3×3 block with a different diagonal, so all
    frequencies of a flux row are propagated at once with the engine's own step propagator (Notes §6). No
    decoherence during the pulse (≲1e-3 for 100 ns); the populations don't depend on the final frame rotation."""
    p = _isolated(parse_params(hidden), [qubit])
    qp = p.qubits[0]
    lv = np.arange(p.n_levels)
    st = ChipState(p)
    probe = {
        "op": "pulse",
        "qubit": 0,
        "amplitude": amp,
        "frequency_ghz": qp.f_max_ghz,
        "duration_ns": duration,
    }
    setup = st._pulse_setup(
        {"phase_rad": 0.0, "drag": 0.0} | probe
    )  # drive samples, step, b operator
    f = np.asarray(freqs, dtype=float)
    z = []
    t0 = time.perf_counter()
    for fl in fluxes:
        det_q = TWO_PI * (
            qp.frequency_ghz(fl) - qp.f_max_ghz
        )  # qubit detuning from its frame at this flux
        delta = TWO_PI * (f - qp.f_max_ghz)  # each drive frequency, same frame
        e = (det_q - delta)[:, None] * lv + TWO_PI * qp.alpha_ghz / 2 * lv * (lv - 1)
        # one 3×3 block per drive frequency: diag(e) in that drive's frame (frame vector 0: populations only)
        static = np.einsum("fs,st->fst", e, np.eye(len(lv))).astype(complex)
        *_, (_, u) = st._pulse_steps(setup | {"static": static, "k": np.zeros(len(lv))}, every=None)
        z.append((1 - np.abs(u[:, 0, 0]) ** 2).tolist())
    curve = np.linspace(-0.5, 0.5, 201)
    return {
        "flux": fluxes,
        "freq": freqs,
        "z": z,
        "curve_flux": curve.tolist(),
        "curve_f01": [qp.frequency_ghz(v) for v in curve],
        "curve_f02_half": [qp.frequency_ghz(v) + qp.alpha_ghz / 2 for v in curve],
        "elapsed_s": time.perf_counter() - t0,
    }


def readout(hidden: dict, qubit: int, shots: int, seed: int) -> dict:
    """Readout of one qubit prepared EXACTLY in |0>, |1>, |2>: clouds, SNR, assignment matrix (nearest centre),
    and an illustration of how the integrated signal builds up (Notes §10)."""
    p = parse_params(hidden)
    ro = p.qubits[qubit].readout
    centers = np.array(ro.centers)
    rng = np.random.default_rng(seed)
    clouds, assign = [], []
    for lvl in range(3):
        pts = centers[lvl] + rng.normal(0, ro.sigma, (shots, 2))
        a = np.argmin(((pts[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
        clouds.append({"i": pts[:, 0].tolist(), "q": pts[:, 1].tolist()})
        assign.append((np.bincount(a, minlength=3) / shots).tolist())
    snr = {
        f"{a}-{b}": float(np.linalg.norm(centers[a] - centers[b]) / ro.sigma)
        for a, b in ((0, 1), (0, 2), (1, 2))
    }
    # ILLUSTRATION ONLY (not part of the model): the resonator rings up with time constant τ_r, so the
    # demodulated signal moves from the origin to its centre; noise averages down as 1/√(integration time).
    tau_r, t_ref = 80.0, 1000.0  # ns
    t = np.linspace(0, 1500, 151)
    ringup = [
        {
            "i": (centers[lvl, 0] * (1 - np.exp(-t / tau_r))).tolist(),
            "q": (centers[lvl, 1] * (1 - np.exp(-t / tau_r))).tolist(),
        }
        for lvl in range(3)
    ]
    t_int = np.linspace(50, 3000, 60)
    sep01 = np.linalg.norm(centers[0] - centers[1])
    sigma_t = ro.sigma * np.sqrt(t_ref / t_int)
    # two Gaussian clouds at distance s: misassignment = ½ erfc(s / (2√2 σ))
    err = [0.5 * math.erfc(sep01 / (2 * math.sqrt(2) * s_)) for s_ in sigma_t]
    return {
        "centers": centers.tolist(),
        "sigma": ro.sigma,
        "clouds": clouds,
        "assignment": assign,
        "snr": snr,
        "ringup": {"t": t.tolist(), "paths": ringup, "tau_r": tau_r},
        "integration": {"t": t_int.tolist(), "error01": err, "t_ref": t_ref},
    }


def chip_info(hidden: dict, flux: list[float] | None = None) -> dict:
    """Per qubit: levels and transitions at the given flux, tuning range, π amplitude; plus the couplings."""
    p = parse_params(hidden)
    flux = flux or [0.0] * p.n_qubits
    curve = np.linspace(-0.5, 0.5, 201)
    qubits = []
    for q, qp in enumerate(p.qubits):
        f01 = qp.frequency_ghz(flux[q])
        qubits.append(
            {
                "f01": f01,
                "f12": f01 + qp.alpha_ghz,
                "f_min": qp.frequency_ghz(0.5),
                "amp_pi_40ns": pi_amplitude(qp, 40.0),
                "t1_us": qp.t1_us,
                "t2_us": qp.t2_us,
                "gamma1_per_us": qp.gamma1 * 1e3,
                "gamma_phi_per_us": qp.gamma_phi * 1e3,
                # what a bought calibration report quotes (before its noise): measured at flux 0 (Notes §12)
                "report_t1_us": measured_value(p, q, "t1_us")[0],
                "report_t2_us": measured_value(p, q, "t2_us")[0],
                "report_freq_ghz": measured_value(p, q, "freq_ghz")[0],
                "curve_flux": curve.tolist(),
                "curve_f01": [qp.frequency_ghz(v) for v in curve],
                "curve_f12": [qp.frequency_ghz(v) + qp.alpha_ghz for v in curve],
            }
        )
    return {
        "qubits": qubits,
        "cz_pairs": [list(x) for x in p.cz_pairs],
        "zz": [list(x) for x in p.zz],
        "blockade": [list(x) for x in p.blockade],
        "exchange": [list(x) for x in p.exchange],
        "memory": p.memory.model_dump() if p.memory else None,
        "couplings": couplings_info(p, flux),
    }


def textbook(hidden: dict) -> dict:
    """The scorer's textbook GHZ circuit (simulator.textbook_circuit: its fidelity is F_base) and the f_base
    written in the device file, to compare with what the Run button gives."""
    p = parse_params(hidden)
    task = f"ghz{p.n_qubits}"
    return {
        "operations": textbook_circuit(task, p),
        "f_base_yaml": ((hidden.get("tasks") or {}).get(task) or {}).get("f_base"),
    }


def _cpb_spectrum(ej: float, ec: float, n_charge: int):
    """Eigen-decomposition of the Cooper-pair box H = 4E_C n² − E_J cos φ in the charge basis (n_g = 0)."""
    ns = np.arange(-n_charge, n_charge + 1)
    off = np.eye(len(ns), k=1) + np.eye(len(ns), k=-1)
    h = (
        np.diag(4 * ec * ns.astype(float) ** 2) - 0.5 * ej * off
    )  # cos φ = (e^{iφ} + e^{−iφ})/2 shifts n by ±1
    w, v = np.linalg.eigh(h)
    return ns, w - w[0], v


def transmon_picture(hidden: dict, qubit: int, flux: float = 0.0, n_charge: int = 25) -> dict:
    """The qubit "as it is" (Notes §2–3): the full Cooper-pair-box Hamiltonian H = 4E_C n² − E_J cos φ, solved
    EXACTLY in the charge basis. E_J and E_C are found so that the exact f01 and α equal our parameters (start
    from the first-order guess E_C = −α, √(8E_JE_C) = f01 + E_C, then Newton). Shows the cosine potential, the
    true levels and wavefunctions, and how far the first-order formulas are (the simulator only needs f01, α)."""
    from scipy.optimize import fsolve

    p = parse_params(hidden)
    qp = p.qubits[qubit]
    f01, alpha = qp.frequency_ghz(flux), qp.alpha_ghz
    ec0 = -alpha
    ej0 = (f01 + ec0) ** 2 / (8 * ec0)

    def residual(x):
        _, e, _ = _cpb_spectrum(x[0], x[1], n_charge)
        return [e[1] - f01, (e[2] - 2 * e[1]) - alpha]

    ej, ec = fsolve(residual, [ej0, ec0], xtol=1e-12)
    ns, e, v = _cpb_spectrum(ej, ec, n_charge)
    phi = np.linspace(-math.pi, math.pi, 301)
    basis = np.exp(1j * np.outer(phi, ns)) / math.sqrt(2 * math.pi)  # charge state n → e^{inφ}/√2π
    levels = []
    for i in range(4):
        dens = np.abs(basis @ v[:, i]) ** 2
        levels.append(
            {
                "energy": float(e[i]),
                "density": (dens / dens.max()).tolist(),
                "charge_weights": (np.abs(v[:, i]) ** 2).tolist(),
            }
        )
    return {
        "phi": phi.tolist(),
        "potential": (ej * (1 - np.cos(phi))).tolist(),
        "charges": ns.tolist(),
        "levels": levels,
        "ej_ghz": float(ej),
        "ec_ghz": float(ec),
        "ratio": float(ej / ec),
        "first_order": {"ej_ghz": ej0, "ec_ghz": ec0},
        "f01": f01,
        "alpha": alpha,
        "f23": float(e[3] - e[2]),
    }


def resonator_picture(
    hidden: dict, qubit: int, f_r: float = 7.0, chi_mhz: float = 1.0, kappa_mhz: float = 2.0
) -> dict:
    """ILLUSTRATION of dispersive readout (Notes §10), NOT used by the simulator (which only uses the IQ
    centres). The resonator frequency shifts with the qubit level (here −χ, +χ, +3χ, arbitrary), so a tone at
    f_probe comes out with a level-dependent amplitude and phase: S21(f) = (κ/2) / (κ/2 + i(f − f_ℓ))."""
    _ = parse_params(hidden).qubits[qubit]
    shifts = [-chi_mhz, chi_mhz, 3 * chi_mhz]
    f = np.linspace(-8, 8, 401)  # MHz around f_r
    curves = []
    for s in shifts:
        s21 = (kappa_mhz / 2) / (kappa_mhz / 2 + 1j * (f - s))
        curves.append({"amp": np.abs(s21).tolist(), "phase": np.angle(s21).tolist()})
    probe = 0.0
    points = []
    for s in shifts:
        z = (kappa_mhz / 2) / (kappa_mhz / 2 + 1j * (probe - s))
        points.append([float(z.real), float(z.imag)])
    return {"f_mhz": f.tolist(), "f_r_ghz": f_r, "curves": curves, "probe_mhz": probe, "iq": points}
