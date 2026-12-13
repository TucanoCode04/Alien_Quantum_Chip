"""Example: a Rabi amplitude sweep on one qubit, then a plot of the raw IQ readout.

    QHACK_URL=...  QHACK_API_KEY=...  python rabi_sweep.py --qubit 0 --points 21 --shots 200
    (PowerShell: $env:QHACK_URL = "..."; $env:QHACK_API_KEY = "..."; python rabi_sweep.py)

It prices the whole sweep first (free) and asks before spending. Needs numpy and matplotlib.
On the development server the readout is random: don't expect oscillations there.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
from qhack_client import Device, QHackError, pulse

COLORS = ["#257de0", "#f47230", "#00b894"]  # colorblind-checked; one per amplitude shown
MARKERS = ["o", "s", "^"]  # second cue, so identity never rests on color alone
INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Rabi amplitude sweep on one qubit. Prices the sweep and asks before spending.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--qubit", type=int, default=0, help="the qubit's label")
    ap.add_argument("--points", type=int, default=21, help="number of amplitudes (>= 2)")
    ap.add_argument("--shots", type=int, default=200, help="shots per amplitude")
    ap.add_argument("--duration", type=float, default=40.0, help="pulse duration in ns")
    ap.add_argument("--max-amp", type=float, default=1.0, help="largest amplitude, 0 < a <= 1")
    ap.add_argument("--yes", action="store_true", help="don't ask before spending")
    ap.add_argument("--out", default="rabi_sweep.png", help="where to save the figure")
    ap.add_argument("--no-show", action="store_true", help="only save the figure")
    args = ap.parse_args(argv)
    if args.points < 2 or not 0 < args.max_amp <= 1:
        ap.error("need --points >= 2 and 0 < --max-amp <= 1")

    dev = Device()  # QHACK_URL and QHACK_API_KEY
    info = dev.info()
    freqs = info["approx_frequencies_ghz"]
    if not 0 <= args.qubit < len(freqs):
        ap.error(f"--qubit must be between 0 and {len(freqs) - 1}")
    freq = freqs[args.qubit]
    amps = np.linspace(0.0, args.max_amp, args.points)
    sweep = [[pulse(args.qubit, amp, freq, args.duration)] for amp in amps]

    # Every point has the same shots, length and measured qubits: quote one, multiply (free).
    estimate = args.points * dev.quote(sweep[0], [args.qubit], args.shots)
    status = dev.status()
    q_now, cap, q0 = status["query_cost_total"], status["query_cost_cap"], dev.pricing()["q0"]
    print(f"{info['name']}: qubit {args.qubit} at ~{freq} GHz, {args.points} x {args.shots} shots")
    print(
        f"estimated cost {estimate:.2f}: Q {q_now:.2f} -> {q_now + estimate:.2f}, "
        f"efficiency {1 / (1 + q_now / q0):.3f} -> {1 / (1 + (q_now + estimate) / q0):.3f}"
    )
    if q_now + estimate > cap:
        print(f"warning: that goes past your cap of {cap:g}: the sweep would stop partway")
    if not args.yes and not confirm("run it? [y/N] "):
        print("nothing spent")
        return 1

    results = []
    try:
        for ops in sweep:
            results.append(dev.run(ops, [args.qubit], args.shots))
    except QHackError as e:  # a lost answer, the cap, the event's end: keep what came back
        print(f"stopped after {len(results)} of {len(sweep)} points: {e}", file=sys.stderr)
        if not results:
            return 1
        amps = amps[: len(results)]
    complete = len(results) == len(sweep)
    iq = np.array([r[args.qubit] for r in results])  # shape (points, shots), complex
    spent = sum(r.cost for r in results)
    if complete:
        print(f"spent {spent:.2f}, Q is now {results[-1].query_cost_total:.2f}")
    else:  # the request that stopped it may still be charged: dev.status() and dev.last_queries() tell
        print(f"spent {spent:.2f} on the {len(results)} points answered")
    plot(amps, iq, args.qubit, args.out, show=not args.no_show)
    print(f"figure saved to {args.out}")
    return 0 if complete else 1  # a sweep cut short: a script that runs this one can tell


def confirm(question: str) -> bool:
    try:
        return input(question).strip().lower() in ("y", "yes")
    except EOFError:  # no keyboard (e.g. run from another program): don't spend
        return False


def plot(amps: np.ndarray, iq: np.ndarray, qubit: int, out: str, show: bool) -> None:
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (clouds, means) = plt.subplots(1, 2, figsize=(11, 4.5))
    shown = sorted({0, len(amps) // 2, len(amps) - 1})  # first, middle and last amplitude
    for k, color, marker in zip(shown, COLORS, MARKERS):
        label = f"amplitude {amps[k]:.2f}"
        clouds.scatter(iq[k].real, iq[k].imag, s=8, color=color, marker=marker, alpha=0.5, lw=0)
        clouds.scatter([], [], s=40, color=color, marker=marker, label=label)  # legend entry
        means.axvline(amps[k], color=color, lw=1.5, alpha=0.6)
    clouds.set(xlabel="I", ylabel="Q", title=f"Qubit {qubit}: raw IQ points, one per shot")
    clouds.set_aspect("equal", adjustable="datalim")
    clouds.legend(frameon=False)
    means.plot(amps, iq.mean(axis=1).real, "o-", color=INK, lw=1.5, ms=4, label="mean I")
    means.plot(amps, iq.mean(axis=1).imag, "s--", color=INK_2, lw=1.5, ms=4, label="mean Q")
    means.set(xlabel="pulse amplitude (a.u.)", ylabel="mean of the IQ points")
    means.set_title("Rabi sweep (colored lines: the amplitudes on the left)")
    means.legend(frameon=False)
    for ax in (clouds, means):
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    if show:
        plt.show()


if __name__ == "__main__":
    sys.exit(main())
