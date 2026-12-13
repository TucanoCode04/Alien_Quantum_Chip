"""How long a request may take (spec §8.4, decided with the physics owner on 8 Dec).

Everything here uses public facts only: the request, the nominal CZ duration and the settings. Never which qubit is
slow, which flux value tunes two qubits together, or anything else of the chip.

1. The cap on a sequence: at most `MAX_CIRCUIT_DURATION_NS` in total (`contracts/`), each CZ counted at its duration,
   the public nominal one when it has none. A longer sequence is refused before it is charged (400, free).
2. The bound: the most seconds the simulation of a request may take, from what it contains (`TimeBounds`: the worst
   case measured on the chip and the server, the same for every qubit and every flux value, times a margin), rounded
   up to `step`. A request whose bound is above `max` is refused before it is charged (400, free): otherwise the time
   limit (3) would give a slow qubit away. The quote shows the bound.
3. The padding and the time limit (state.py, simpool.py): the answer waits until the bound, counted from when the
   simulation starts, so its time tells nothing of the chip; past twice the bound the simulation is stopped.
"""

import json
import math
from dataclasses import asdict, dataclass, fields

from fastapi import HTTPException

from qhack.contracts import MAX_CIRCUIT_DURATION_NS, Experiment, circuit_duration_ns

# Durations are floats: a sum that lands exactly on the cap must not fail by rounding.
_ROUNDING_NS = 1e-6


def check_duration(operations: list, nominal_cz_ns: float) -> None:
    """400 if the sequence lasts longer than the cap. Public facts only: the request and the nominal CZ."""
    total = circuit_duration_ns(operations, nominal_cz_ns)
    if total > MAX_CIRCUIT_DURATION_NS + _ROUNDING_NS:
        raise HTTPException(
            400,
            f"the sequence lasts {total:g} ns, more than the {MAX_CIRCUIT_DURATION_NS:g} ns allowed in total "
            f"(pulses, CZs and idles; a CZ without duration_ns lasts the nominal {nominal_cz_ns:g} ns)",
        )


@dataclass(frozen=True)
class TimeBounds:
    """Seconds of simulation, at most, for each part of a request: the worst case measured on the chip and the server
    (`cli time-bounds`), the same for every qubit. Set with TIME_BOUNDS (JSON; the keys it leaves out keep the values
    below). The defaults are cautious: the larger of the dev and the challenge devices with Davide's M6 physics (8
    Dec), and of the challenge device on 9 Dec (his PR #42, every pulse variant: `time_bounds.AMPLITUDES`), measured
    on Filippo's PC with 8 simulations at once (each 1.9 to 2.5 times as long as alone), rounded up. The challenge
    device redesigned on 10 Dec (Davide's PR #56) measured every part below them (in the image, 8 at once). Since PR
    #42 the dev device's strongest long pulses are slower (~8 s alone for 1000 ns at amplitude 1): measure it before
    a load test on it."""

    base: float = 0.015  # every simulation: start, readout of every shot, answer
    pulse: float = 0.61  # each pulse,
    pulse_ns: float = 0.013  # and each ns of it
    cz: float = 0.2  # each CZ
    idle: float = 0.09  # each idle
    free_ns: float = 2e-6  # each ns of idle or CZ while every flux is 0,
    tuned_free_ns: float = 6e-4  # and once a flux is not 0
    flux: float = 0.0025  # each flux change
    task: float = 0.03  # scoring a task attempt, on top of simulating it
    report: float = 0.001  # a calibration report
    margin: float = 1.5  # the sum above is multiplied by this
    step: float = 0.5  # the bound is rounded up to a multiple of this
    max: float = 120.0  # requests whose bound is above: refused (400, free)

    def __post_init__(self):
        for f in fields(self):
            if not (math.isfinite(getattr(self, f.name)) and getattr(self, f.name) >= 0):
                raise ValueError(f"TIME_BOUNDS: {f.name} must be a number >= 0")
        if self.margin < 1 or self.step <= 0 or self.max <= 0:
            raise ValueError("TIME_BOUNDS: margin must be >= 1, step and max > 0")

    @classmethod
    def parse(cls, raw: str) -> "TimeBounds":
        """From TIME_BOUNDS: a JSON object; the keys it leaves out keep their default."""
        values = json.loads(raw)
        if not isinstance(values, dict) or not values.keys() <= {f.name for f in fields(cls)}:
            raise ValueError(
                f"TIME_BOUNDS: a JSON object with keys among {[f.name for f in fields(cls)]}"
            )
        # "60" would break the checks of __post_init__ (a TypeError), true would pass them as 1
        if bad := [
            k for k, v in values.items() if isinstance(v, bool) or not isinstance(v, int | float)
        ]:
            raise ValueError(f"TIME_BOUNDS: {bad[0]} must be a number >= 0")
        return cls(**values)

    def as_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    def _rounded(self, seconds: float) -> float:
        # round(): 7 steps of 0.1 is 0.7, not 0.7000000000000001
        return round(math.ceil(self.margin * seconds / self.step - 1e-9) * self.step, 6)

    def _operations(self, operations: list, nominal_cz_ns: float) -> float:
        total, tuned = 0.0, set()  # the qubits whose flux is not 0, from the request itself
        for op in operations:
            free_ns = self.tuned_free_ns if tuned else self.free_ns
            if op.op == "pulse":
                total += self.pulse + self.pulse_ns * op.duration_ns
            elif op.op == "cz":
                ns = op.duration_ns if op.duration_ns is not None else nominal_cz_ns
                total += self.cz + free_ns * ns
            elif op.op == "idle":
                total += self.idle + free_ns * op.duration_ns
            elif op.op == "set_flux":
                total += self.flux
                (tuned.add if op.flux != 0 else tuned.discard)(op.qubit)
        return total

    def for_experiment(self, exp: Experiment, nominal_cz_ns: float) -> float:
        return self._rounded(self.base + self._operations(exp.operations, nominal_cz_ns))

    def for_task(self, operations: list, nominal_cz_ns: float) -> float:
        return self._rounded(self.base + self._operations(operations, nominal_cz_ns) + self.task)

    def for_report(self) -> float:
        return self._rounded(self.base + self.report)


def check_seconds(bounds: TimeBounds | None, seconds: float | None) -> None:
    """400 (before charging) if a request's bound is above the maximum."""
    if bounds is not None and seconds is not None and seconds > bounds.max:
        raise HTTPException(
            400,
            f"too long to simulate: up to {seconds:g} s, more than the {bounds.max:g} s allowed; split it into "
            f"shorter sequences (POST /experiments/quote shows the seconds of an experiment)",
        )
