"""`cli time-bounds`: measure TIME_BOUNDS (timing.TimeBounds) on this machine, for the chip of DEVICE_CONFIG.

A black box: it times requests that a team could send and keeps the slowest; it reads nothing of the chip's hidden
part. Each part of a request is timed after a context: first a short pulse on every qubit (so whatever a qubit hides is
active), then every flux at 0, or the flux setting that a scan found slowest. Pulses on every qubit, CZs on every
pair, the slowest kept. A pulse is timed in many variants (its drive frequency, amplitude and DRAG: see AMPLITUDES).

The parts are timed alone. A simulation is slower when every worker is busy: with `--parallel N` it then times a
fixed request alone and in N processes at once, and multiplies every part by how much slower it got. Run it on the
event's server before the event, with N = the number of workers. It takes ~10 minutes (9 on Filippo's PC).
"""

import itertools
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, replace

import numpy as np

from qhack.contracts import MAX_CZ_NS, MAX_SHOTS, Experiment, TaskSubmission

from .finite import MAX_DRAG
from .simpool import load_backend
from .state import load_device
from .timing import TimeBounds

# the contract allows a flux of ±0.5; a slow setting can be narrow, so the grid is fine
FLUX_GRID = [round(float(x), 3) for x in np.linspace(-0.5, 0.5, 41) if abs(x) > 1e-9]
RANDOM_SETTINGS = 30  # random flux settings of several qubits at once, on top of the grid
PULSE_NS = (1, 100, 1000)  # the pulses timed in each case
# A pulse's time depends on more than its length (the engine since 9 Dec): a drive whose frequency reaches other
# qubits' lines brings them into the simulation, and a stronger drive (amplitude, DRAG) is cut into more pieces. A
# pulse at another qubit's frequency took up to ~4x as long as at its own (9 Dec), ~7x with a DRAG of 50 or more.
# A team can send any of these, so every pulse is first timed at PROBE_NS in each variant (the drive at the qubit's
# approximate frequency, beside it, and at every other qubit's; each amplitude; each DRAG), and the TOP slowest
# variants are timed at every length.
AMPLITUDES = (0.3, 1.0)
DRAGS = (0.0, MAX_DRAG)  # up to the largest DRAG the platform accepts
# beside the qubit's own line (a transmon's 1-2 line is a few hundred MHz below it)
OFFSETS_GHZ = (-0.25, -0.12, 0.25)
PROBE_NS = 100
TOP = 3
MEASURED = (
    "base",
    "pulse",
    "pulse_ns",
    "cz",
    "idle",
    "free_ns",
    "tuned_free_ns",
    "flux",
    "task",
    "report",
)


def measure(simulator: str, device_path: str, seed: int = 0) -> dict[str, float]:
    """The slowest time of each part of a request (TimeBounds' fields, in seconds), from one copy."""
    sim, scorer = load_backend(simulator)
    device = load_device(device_path)
    freq = device.public.approx_frequencies_ghz
    n = len(freq)

    def run(ops, measure=(0,), shots=1) -> float:
        """Seconds to simulate; a short one twice, the faster kept (a pause of the machine is not the chip's)."""
        exp = Experiment.model_validate(
            {"operations": ops, "measure": list(measure), "shots": shots}
        )
        best = math.inf
        for _ in range(2):
            t0 = time.perf_counter()
            sim.run(device, exp, np.random.default_rng(0))
            best = min(best, time.perf_counter() - t0)
            if best > 0.5:
                break
        return best

    def pulse(q, ns, variant=None):
        return {
            "op": "pulse",
            "qubit": q,
            "amplitude": 0.3,
            "frequency_ghz": freq[q],
            "duration_ns": ns,
        } | (variant or {})

    def variants(q) -> list[dict]:
        beside = [freq[q] + d for d in (0.0, *OFFSETS_GHZ)]
        drives = beside + [f for j, f in enumerate(freq) if j != q]
        return [
            {"frequency_ghz": f, "amplitude": a, "drag": d}
            for f in drives
            if f > 0
            for a in AMPLITUDES
            for d in DRAGS
        ]

    def flux(q, x):
        return {"op": "set_flux", "qubit": q, "flux": x}

    def idle(ns):
        return {"op": "idle", "duration_ns": ns}

    def cz(a, b, ns):
        return {"op": "cz", "qubits": [a, b], "duration_ns": ns}

    before: dict[str, float] = {}

    def extra(context: list, ops: list) -> float:
        """Seconds that `ops` add after `context`."""
        key = repr(context)
        if key not in before:
            before[key] = run(context)
        return max(0.0, run(context + ops) - before[key])

    out = dict.fromkeys(MEASURED, 0.0)
    out["base"] = run([], measure=range(n), shots=MAX_SHOTS)
    every = [pulse(q, 20) for q in range(n)]
    rng = np.random.default_rng(seed)
    settings = [[flux(q, x)] for q in range(n) for x in FLUX_GRID]
    for _ in range(RANDOM_SETTINGS):
        some = rng.choice(n, size=int(rng.integers(2, n + 1)), replace=False)
        settings.append([flux(int(q), round(float(rng.uniform(-0.5, 0.5)), 3)) for q in some])
    # the slowest settings first (scanned without the pulses before, which only make everything slower; it is
    # quicker); one timing is noisy, so idles and CZs are timed at the three slowest, after the pulses
    slowest = sorted(settings, key=lambda s: run(s + [idle(2_000)]), reverse=True)[:3]
    contexts = [("free_ns", [], 200_000)] + [("tuned_free_ns", s, 20_000) for s in slowest]
    worst = dict.fromkeys(PULSE_NS, 0.0)  # the slowest pulse of each length, over every case
    for i, (slope, setting, long_ns) in enumerate(contexts):
        context = every + setting
        # pulses at flux 0 and at the slowest setting: right after the context, and the first one on their qubit
        for q in range(n if i < 2 else 0):
            slow = sorted(
                variants(q), key=lambda v: extra(context, [pulse(q, PROBE_NS, v)]), reverse=True
            )[:TOP]
            for c, v in itertools.product(
                (context, [p for p in every if p["qubit"] != q] + setting), slow
            ):
                times = {ns: extra(c, [pulse(q, ns, v)]) for ns in PULSE_NS}
                per_ns = (times[PULSE_NS[2]] - times[PULSE_NS[1]]) / (PULSE_NS[2] - PULSE_NS[1])
                out["pulse_ns"] = max(out["pulse_ns"], per_ns)
                worst = {ns: max(worst[ns], times[ns]) for ns in PULSE_NS}
        first = extra(context, [idle(1)])
        out["idle"] = max(out["idle"], first)
        per_ns = (extra(context, [idle(long_ns)]) - first) / (long_ns - 1)
        out[slope] = max(out[slope], per_ns)
        for a, b in itertools.combinations(range(n), 2):
            # a CZ is time like an idle, plus its own part: that part covers the shortest and the longest CZ
            # (over 1000 ns, the difference is too small to measure a slope of its own at flux 0)
            longest = extra(context, [cz(a, b, MAX_CZ_NS)]) - per_ns * MAX_CZ_NS
            out["cz"] = max(out["cz"], extra(context, [cz(a, b, 1)]), longest)
    # One line above every case: the steepest slope, and the fixed part that puts it above the slowest pulse of each
    # length (taking each case's own fixed part would add the largest one to the steepest slope)
    out["pulse"] = max(0.0, *(worst[ns] - out["pulse_ns"] * ns for ns in PULSE_NS))
    changes = [flux(i % n, round(0.1 * (1 + i % 3), 3)) for i in range(100)]
    out["flux"] = extra(every, changes) / len(changes)
    # every task: scoring one can take longer than another (each its own target and fidelity), the slowest kept
    ops = every + [cz(q, q + 1, None) for q in range(n - 1)]
    for task in device.public.tasks:
        sub = TaskSubmission.model_validate({"task_id": task.id, "operations": ops})
        t0 = time.perf_counter()
        scorer.score_task(device, sub)
        out["task"] = max(out["task"], time.perf_counter() - t0 - run(ops))
    for parameter in device.public.calibration_parameters:
        t0 = time.perf_counter()
        sim.calibration_report(device, parameter, np.random.default_rng(0))
        out["report"] = max(out["report"], time.perf_counter() - t0)
    return out


def _reference(simulator: str, device_path: str, barrier, repeats: int) -> list[float]:
    """Seconds of a fixed request, `repeats` times; with a barrier, once every copy is ready (all at the same time)."""
    sim, _ = load_backend(simulator)
    device = load_device(device_path)
    freq = device.public.approx_frequencies_ghz
    n = len(freq)
    ops = [
        {"op": "pulse", "qubit": q, "amplitude": 0.3, "frequency_ghz": freq[q], "duration_ns": 40}
        for q in range(n)
    ]
    ops += [{"op": "cz", "qubits": [q, q + 1]} for q in range(n - 1)]
    ops += [{"op": "set_flux", "qubit": 0, "flux": 0.1}, {"op": "idle", "duration_ns": 2_000}]
    exp = Experiment.model_validate({"operations": ops, "measure": list(range(n)), "shots": 100})
    sim.run(device, exp, np.random.default_rng(0))  # warm up
    if barrier is not None:
        barrier.wait(timeout=600)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        sim.run(device, exp, np.random.default_rng(0))
        times.append(time.perf_counter() - t0)
    return times


def load_factor(simulator: str, device_path: str, parallel: int, repeats: int = 5) -> float:
    """How much slower a simulation is with `parallel` at once than alone, at least 1: the 90th percentile of the
    times at once over the best time alone."""
    alone = max(min(_reference(simulator, device_path, None, 3)), 1e-6)
    spawn = multiprocessing.get_context("spawn")
    # as many processes as simulations: each one waits at the barrier in its own process
    with spawn.Manager() as manager, ProcessPoolExecutor(parallel, mp_context=spawn) as ex:
        barrier = manager.Barrier(parallel)
        copies = [
            ex.submit(_reference, simulator, device_path, barrier, repeats) for _ in range(parallel)
        ]
        busy = sorted(t for c in copies for t in c.result())
    return max(1.0, busy[int(0.9 * (len(busy) - 1))] / alone)


def measure_bounds(
    simulator: str, device_path: str, parallel: int, start: TimeBounds
) -> tuple[TimeBounds, float]:
    """`start` with the measured fields: each part timed alone, times the load factor of `parallel` workers at once
    (rounded up). Also returns the factor."""
    alone = measure(simulator, str(device_path))
    factor = load_factor(simulator, str(device_path), parallel) if parallel > 1 else 1.0
    return replace(start, **{k: _up(v * factor) for k, v in alone.items()}), factor


def _up(x: float) -> float:
    """Rounded up to two significant digits."""
    if x <= 0:
        return 0.0
    scale = 10 ** (math.floor(math.log10(x)) - 1)
    return round(math.ceil(x / scale - 1e-9) * scale, 12)


def describe(bounds: TimeBounds, nominal_cz_ns: float, n: int) -> list[str]:
    """What the bounds mean for a few requests, for the organiser who measured them."""
    every = [
        {"op": "pulse", "qubit": q, "amplitude": 0.3, "frequency_ghz": 5.0, "duration_ns": 20}
        for q in range(n)
    ]
    examples = {
        "a pulse of 40 ns": [every[0] | {"duration_ns": 40}],
        "a pulse of 1000 ns": [every[0] | {"duration_ns": 1000}],
        "a pulse on each qubit, then a CZ on each neighbour pair": every
        + [{"op": "cz", "qubits": [q, q + 1]} for q in range(n - 1)],
        "an idle of 100 µs at flux 0": [every[0], {"op": "idle", "duration_ns": 100_000}],
        "an idle of 200 µs after a flux change": [
            every[0],
            {"op": "set_flux", "qubit": 0, "flux": 0.1},
            {"op": "idle", "duration_ns": 199_980},
        ],
    }
    lines = [f"{f.name:>14} = {getattr(bounds, f.name):g}" for f in fields(bounds)]
    for name, ops in examples.items():
        seconds = bounds.for_experiment(
            Experiment.model_validate({"operations": ops, "measure": [0], "shots": 1}),
            nominal_cz_ns,
        )
        refused = "  (refused: above max)" if seconds > bounds.max else ""
        lines.append(f"{name}: {seconds:g} s{refused}")
    return lines
