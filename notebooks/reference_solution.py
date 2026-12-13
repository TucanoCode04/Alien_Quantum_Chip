# %% [markdown]
# # Reference solution: `ghz5` and `w5` from scratch, as a team
#
# **Organisers only** (it names the chip's hidden laws). The proof that the challenge is solvable: starting from
# what a team knows (the handout and `GET /device`), it finds what each task needs, through the public API only,
# and submits a GHZ and a W state that beat the textbook circuits (F' > 0). It also measures **what a careful
# campaign costs (Q)**: that number sets Q0 and the costs (spec §7).
#
# Rewritten on 10 Dec for the redesigned chip (after the first blind AI test): the blockade is subtler (a 40 ns
# pulse no longer cleanly misses, the native conditional gate needs a selective pulse), the memory sits on a qubit
# that every GHZ must pulse twice, and there is a second task, `w5`.
#
# It uses only the participants' client (`client/qhack_client.py`) against a server. Never the hidden
# parameters: they appear only in the last cell, to compare. Run a local server first (GUIDE.md §3, or
# without Docker, a fresh database and no padding so it runs in minutes):
#
# ```powershell
# $env:DATABASE_URL="sqlite:///$HOME/qhack-ref.db"; $env:DEVICE_CONFIG="device_configs/challenge_device.yaml"
# $env:SIMULATOR="physics"; $env:PADDING="0"; $env:TIME_BOUNDS="off"; $env:RATE_LIMIT_PER_MINUTE="100000"
# .venv\Scripts\python -m qhack.platform.cli create-team "Reference"      # prints the key
# .venv\Scripts\uvicorn qhack.platform.main:app --port 8010
# ```
# then set `QHACK_URL=http://localhost:8010` and `QHACK_API_KEY=<the key>` for this notebook.
#
# The campaign, in order: readout clouds → spectroscopy → Rabi → Ramsey (each qubit's frequency to ~50 kHz) →
# which pairs CZ couples → a pulse that "misses" when another qubit is excited (**the blockade**) → a qubit whose
# frequency moves after it has been driven (**the memory**, and its period) → a GHZ that uses both → the hub's
# flux and its exchange with each neighbour → a W state made by hopping one excitation around.

# %%
import math
import os
import sys

import numpy as np
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath("__file__")), "..", "client"))
sys.path.insert(0, os.path.join(os.getcwd(), "client"))
from qhack_client import Device

dev = Device(verbose=False)
info = dev.info()
N = info["n_qubits"]
F_APPROX = info["approx_frequencies_ghz"]
T_CZ = info["nominal_cz_duration_ns"]
Q_LOG = []  # (step, Q after it)
Q_START = dev.status()["query_cost_total"]  # Q already spent by this key before the notebook


def q_now() -> float:
    return dev.status()["query_cost_total"] - Q_START


def step_done(name: str) -> None:
    Q_LOG.append((name, q_now()))
    print(f"{name:32s} Q = {Q_LOG[-1][1]:7.1f}")


print(info["name"], "| approx frequencies:", F_APPROX, "| nominal CZ:", T_CZ, "ns")

# %% [markdown]
# ## Helpers
#
# One pulse shape everywhere: 40 ns for gates. The lifted Gaussian's area is computed from the handout's formula
# (§3.2), so a rotation angle maps to an amplitude once a qubit's drive strength K is known.

# %%
SHOTS = 200
T_GATE = 40.0


def envelope_area(T: float) -> float:
    """∫ g dτ / T for the handout's lifted Gaussian (σ = T/4)."""
    tau = (np.arange(4000) + 0.5) / 4000 * T
    s = T / 4
    e0 = math.exp(-((T / 2) ** 2) / (2 * s**2))
    return float(np.mean((np.exp(-((tau - T / 2) ** 2) / (2 * s**2)) - e0) / (1 - e0)))


AREA = envelope_area(T_GATE)
T_SEL = (
    100.0  # a "selective" pulse: its line (~1/T wide) well inside a blockade shift of tens of MHz
)


def pulse(q, amp, f, T=T_GATE, phase=0.0, drag=0.0):
    return {"op": "pulse", "qubit": q, "amplitude": float(amp), "frequency_ghz": float(f), "duration_ns": T,
            "phase_rad": float(phase), "drag": float(drag)}  # fmt: skip


def cz(a, b):
    return {"op": "cz", "qubits": [a, b]}


def idle(t):
    return (
        [{"op": "idle", "duration_ns": float(t)}] if t > 0 else []
    )  # a list: the server refuses an idle of 0 ns


def run(ops, measure, shots=SHOTS):
    return dev.run(ops, measure, shots)


# %% [markdown]
# ## 1. Readout: the |0⟩ cloud of every qubit
#
# One shot of nothing, all qubits read: the centre of each qubit's |0⟩ cloud.

# %%
r = run([], list(range(N)), shots=500)
C0 = np.array([r[q].mean() for q in range(N)])
SIG = np.array([np.std(r[q].real) for q in range(N)])
print("|0> centres:", np.round(C0, 2), " spread:", np.round(SIG, 2))
step_done("readout |0>")

# %% [markdown]
# ## 2. Spectroscopy
#
# A weak 200 ns pulse swept ±40 MHz around each approximate frequency; the signal is how far the mean IQ point
# moves from the |0⟩ centre. A Gaussian fit gives the line to ~1 MHz.


# %%
def gauss(x, a, x0, w, c):
    return a * np.exp(-((x - x0) ** 2) / (2 * w**2)) + c


F_SPEC = []
for q in range(N):
    fs = F_APPROX[q] + np.arange(-0.040, 0.0401, 0.002)
    sig = np.array(
        [abs(run([pulse(q, 0.06, f, T=200.0)], [q], shots=100)[q].mean() - C0[q]) for f in fs]
    )
    k = int(np.argmax(sig))
    p, _ = curve_fit(gauss, fs, sig, p0=[sig[k], fs[k], 0.003, 0.0])
    F_SPEC.append(float(p[1]))
    print(f"q{q}: line at {p[1]:.4f} GHz (approx {F_APPROX[q]})")
step_done("spectroscopy")

# %% [markdown]
# ## 3. Rabi: the amplitude of a 40 ns π-pulse
#
# Amplitude 0 → 1 at the measured line. The |1⟩ centre is where the response is largest; the oscillation's
# period gives the π amplitude (and K = 1 / (2 · a_π · area · T)).


# %%
def p1_from(points: np.ndarray, c0: complex, c1: complex) -> float:
    """Fraction of shots nearer the |1> centre than the |0> centre."""
    return float(np.mean(np.abs(points - c1) < np.abs(points - c0)))


def cosine(a, a_pi, amp, off):
    return off - amp * np.cos(np.pi * a / a_pi)


A_PI, C1, KS = [], [], []
amps = np.linspace(0, 1, 21)
for q in range(N):
    shots = [run([pulse(q, a, F_SPEC[q])], [q], shots=100)[q] for a in amps]
    dist = np.array([abs(s.mean() - C0[q]) for s in shots])
    # coarse period from the first maximum, then a fit
    best = None
    for guess in np.linspace(0.08, 1.2, 60):
        try:
            p, _ = curve_fit(cosine, amps, dist, p0=[guess, dist.max() / 2, dist.max() / 2])
        except RuntimeError:
            continue
        err = np.sum((cosine(amps, *p) - dist) ** 2)
        if p[0] > 0.02 and (best is None or err < best[1]):
            best = (p, err)
    a_pi = float(best[0][0])
    one = run([pulse(q, a_pi, F_SPEC[q])], [q], shots=500)[q]
    C1.append(complex(one.mean()))
    A_PI.append(a_pi)
    KS.append(1 / (2 * a_pi * AREA * T_GATE))
    print(f"q{q}: π amplitude {a_pi:.3f}  (K ≈ {KS[-1]:.3f} GHz/a.u.)  P1 after π: "
          f"{p1_from(one, C0[q], C1[-1]):.3f}")  # fmt: skip
C1 = np.array(C1)
step_done("rabi")

# %% [markdown]
# ### 3b. Spectroscopy again, at the right power
#
# The first spectroscopy used the same amplitude on every qubit, before we knew their drive strengths: on a
# strongly driven qubit it overdrives the line, which broadens and can pull the fitted centre by a few MHz (q4 here).
# Now a 200 ns π-pulse on each, ±6 MHz in 1 MHz steps.


# %%
def lorentz_like(x, a, x0, w, c):
    return a / (1 + ((x - x0) / w) ** 2) + c


for q in range(N):
    a200 = A_PI[q] * T_GATE * AREA / (200.0 * envelope_area(200.0))
    fs = F_SPEC[q] + np.arange(-0.006, 0.00601, 0.001)
    p1 = np.array(
        [p1_from(run([pulse(q, a200, f, T=200.0)], [q], shots=100)[q], C0[q], C1[q]) for f in fs]
    )
    k = int(np.argmax(p1))
    p, _ = curve_fit(lorentz_like, fs, p1, p0=[p1[k], fs[k], 0.002, 0.0])
    print(f"q{q}: {p[1]:.4f} GHz (first pass {F_SPEC[q]:.4f})")
    F_SPEC[q] = float(p[1])
step_done("spectroscopy, fine")

# %% [markdown]
# ## 4. Ramsey: each frequency to ~50 kHz
#
# A GHZ keeps qubits in superposition for ~0.5 µs: a 1 MHz error there is a whole radian. Two π/2 pulses
# driven 3 MHz above the line, 0–1.5 µs apart: the fringe frequency is 3 MHz plus the error.


# %%
def fringe(t, nu, amp, off, ph, tau):
    return off + amp * np.exp(-t / tau) * np.cos(2 * np.pi * nu * t + ph)


F_Q = []
delays = np.linspace(0, 1500, 31)
for q in range(N):
    fd = F_SPEC[q] + 0.003
    half = A_PI[q] / 2
    p1 = np.array([p1_from(run([pulse(q, half, fd), *idle(t), pulse(q, half, fd)], [q], shots=100)[q], C0[q], C1[q])
                   for t in delays])  # fmt: skip
    best = None
    for nu0 in np.linspace(0.0005, 0.006, 23):
        try:
            p, _ = curve_fit(fringe, delays, p1, p0=[nu0, 0.5, 0.5, 0.0, 5000.0], maxfev=4000)
        except RuntimeError:
            continue
        err = np.sum((fringe(delays, *p) - p1) ** 2)
        if best is None or err < best[1]:
            best = (p, err)
    nu = abs(best[0][0])
    F_Q.append(fd - nu)  # the drive is above the line by nu
    print(f"q{q}: {F_Q[-1]:.5f} GHz  (spectroscopy {F_SPEC[q]:.4f}, fringe {nu * 1e3:.3f} MHz)")
step_done("ramsey")

# %% [markdown]
# ## 5. Which pairs does CZ couple?
#
# For each pair (a, b): a in |1⟩, then a Ramsey on b with the CZ in the middle. Coupled: the conditional phase π
# flips b (P1(b) ≈ 1). Not coupled: b comes back to |0⟩.


# %%
def x_pi(q, f=None):
    return pulse(q, A_PI[q], F_Q[q] if f is None else f)


def amp_for(q, angle, T):
    """Amplitude of a T-long pulse that rotates q by `angle` (the area scales with T · area(T))."""
    return A_PI[q] * (angle / np.pi) * T_GATE * AREA / (T * envelope_area(T))


def y_half(q, sign=+1, f=None):
    return pulse(q, A_PI[q] / 2, F_Q[q] if f is None else f, phase=sign * np.pi / 2)


COUPLED = []
for a in range(N):
    for b in range(a + 1, N):
        r = run([x_pi(a), y_half(b), cz(a, b), y_half(b, -1)], [b])
        p = p1_from(r[b], C0[b], C1[b])
        print(f"CZ({a},{b}): P1({b}) = {p:.2f}", "coupled" if p > 0.7 else "")
        if p > 0.7:
            COUPLED.append((a, b))
print("coupled pairs:", COUPLED)
step_done("coupling map")

# %% [markdown]
# ## 6. A pulse that misses: the blockade
#
# The textbook says a π-pulse on i flips i whatever the other qubits do. Check it: excite j first, then a π-pulse
# on i at its own line. Where it fails, i's line has moved: find where with a spectroscopy of i with j excited.
#
# On this chip the 40 ns pulse only *partly* misses (it is ~25 MHz wide, the shift is not much more): it looks
# like a bad π-pulse. The spectroscopy therefore uses selective pulses (T_SEL), and so does the GHZ below.

# %%
BLOCKADE = {}
for i in range(N):
    for j in range(N):
        if i == j:
            continue
        r = run([x_pi(j), x_pi(i)], [i])
        p = p1_from(r[i], C0[i], C1[i])
        if p < 0.8:
            print(f"π on q{i} with q{j} in |1>: P1 = {p:.2f}  ← misses")
            BLOCKADE[(i, j)] = None
step_done("blockade search")

for i, j in sorted(BLOCKADE):
    if j < i and BLOCKADE.get((j, i)) is not None:
        # same pair seen from the other side: check the same shift with one experiment
        f = F_Q[i] + BLOCKADE[(j, i)]
        p = p1_from(
            run([x_pi(j), pulse(i, amp_for(i, np.pi, T_SEL), f, T=T_SEL)], [i])[i], C0[i], C1[i]
        )
        BLOCKADE[(i, j)] = BLOCKADE[(j, i)]
        print(f"q{i} with q{j} in |1>: the same shift flips it, P1 = {p:.2f} (symmetric)")
        continue
    a_sel = amp_for(i, np.pi, T_SEL)
    fs = F_Q[i] + np.arange(-0.15, 0.1501, 0.005)
    sig = np.array(
        [
            p1_from(run([x_pi(j), pulse(i, a_sel, f, T=T_SEL)], [i], shots=100)[i], C0[i], C1[i])
            for f in fs
        ]
    )
    k = int(np.argmax(sig))
    fine = fs[k] + np.arange(-0.004, 0.00401, 0.0005)
    sig2 = np.array([p1_from(run([x_pi(j), pulse(i, a_sel, f, T=T_SEL)], [i], shots=100)[i], C0[i], C1[i])
                     for f in fine])  # fmt: skip
    BLOCKADE[(i, j)] = float(fine[int(np.argmax(sig2))] - F_Q[i])
    print(f"q{i} with q{j} in |1>: its line moves by {BLOCKADE[(i, j)] * 1e3:+.1f} MHz")
step_done("blockade shifts")

# %% [markdown]
# ## 7. A qubit that remembers: the memory
#
# Drive each qubit hard, then a Ramsey on it. A textbook qubit doesn't care what was done to it before; a qubit
# with a memory has moved.
#
# Two traps we fell into on the first runs, both worth knowing:
# - pumping with resonant 2π pulses (fast ones), the qubit with the strong drive (q4) "remembered" too: it was
#   **leakage**, population left in |2⟩ that the classifier calls |1⟩;
# - pumping with resonant pulses at all: once the host's line has moved, its own pump pulses miss, and the host
#   no longer comes back to |0⟩, which looks like any other error.
#
# So the pump drives each qubit **far off resonance** (300 MHz above its line, above all its transitions): strong
# pulses that leave the qubit itself untouched. A control reads the qubit right after the pump (it must still be
# in |0⟩); then a Ramsey shows whether its line has moved. Two Ramsey waits: a third trap, on the redesigned chip
# the 60 ns Ramsey alone missed the host, its phase being close to a whole turn.

# %%
MEMORY = {}
for q in range(N):
    pump = [pulse(q, 1.0, F_Q[q] + 0.3, T=200.0) for _ in range(3)]
    control = p1_from(run(pump, [q])[q], C0[q], C1[q])
    seen = []
    for wait in (20, 60):  # two waits: a shift can turn the phase by a whole turn at one of them
        ramsey = [y_half(q), *idle(wait), y_half(q, -1)]
        base = p1_from(run(ramsey, [q])[q], C0[q], C1[q])
        after = p1_from(run(pump + ramsey, [q])[q], C0[q], C1[q])
        seen.append((after - base, base, after, wait))
    d, base, after, wait = max(seen, key=lambda s: abs(s[0]))
    MEMORY[q] = (d, control)
    flag = "← remembers" if abs(d) > 0.1 and control < 0.1 else ""
    print(
        f"q{q}: Ramsey ({wait} ns) P1 {base:.2f} → {after:.2f} after the pump (right after it: {control:.2f}) {flag}"
    )
HOSTS = [q for q, (d, c) in MEMORY.items() if abs(d) > 0.1 and c < 0.1]
step_done("memory search")

# %% [markdown]
# ### 7b. How far the host's line moves, and the window that hides it
#
# After the pump the memory is surely excited: a Ramsey on the host driven at its normal line then beats at the
# shift χ_g. Its period matters for the GHZ: the host must sit in superposition through a CZ window, and only a
# window that lasts a whole number of periods leaves no trace of the memory (each shot's memory is either
# excited or not: we can't correct the phase, only make it a multiple of 2π).
#
# Rather than trusting a formula for the window, measure it: the host's GHZ window (short Y/2, CZ with its
# partner, an idle x, short −Y/2) as a plain Ramsey with the partner in |0⟩. Without a memory the host returns
# to |0⟩; with it, it returns by the fraction whose phase is a multiple of 2π. The best x is the minimum of P1.
# Short (10 ns) pulses on the host: their line (~100 MHz) is far wider than χ_g, so the second pulse works in
# both memory states.

# %%
T_HOST = 10.0
CHI_G, HOST_IDLE = {}, {}
for q in HOSTS:
    pump = [pulse(q, 1.0, F_Q[q] + 0.3, T=200.0) for _ in range(3)]
    ds = np.arange(0, 251, 10.0)
    p1 = np.array([p1_from(run(pump + [y_half(q), *idle(d), y_half(q, -1)], [q], shots=100)[q], C0[q], C1[q])
                   for d in ds])  # fmt: skip
    best = None
    for nu0 in np.linspace(0.002, 0.02, 19):
        try:
            p, _ = curve_fit(fringe, ds, p1, p0=[nu0, 0.5, 0.5, 0.0, 5000.0], maxfev=4000)
        except RuntimeError:
            continue
        err = np.sum((fringe(ds, *p) - p1) ** 2)
        if best is None or err < best[1]:
            best = (p, err)
    CHI_G[q] = abs(best[0][0])
    partner = next(a if b == q else b for a, b in COUPLED if q in (a, b))
    h = amp_for(q, np.pi / 2, T_HOST)
    xs = np.arange(0, 131, 10.0)
    win = np.array([p1_from(run([pulse(q, h, F_Q[q], T=T_HOST, phase=np.pi / 2), cz(partner, q), *idle(x),
                                 pulse(q, h, F_Q[q], T=T_HOST, phase=-np.pi / 2)], [q], shots=200)[q], C0[q], C1[q])
                    for x in xs])  # fmt: skip
    HOST_IDLE[q] = float(xs[int(np.argmin(win))])
    print(
        f"q{q}: the memory moves the line by {CHI_G[q] * 1e3:.2f} MHz (period {1 / CHI_G[q]:.0f} ns); "
        f"window P1 by idle {dict(zip(xs.astype(int), np.round(win, 2)))} → idle {HOST_IDLE[q]:.0f} ns"
    )
step_done("memory period and window")

# %% [markdown]
# ## 8. The GHZ
#
# A spanning tree over two kinds of edges:
# - a **CZ pair** (a → b): Y/2 on b at the start, CZ(a, b), −Y/2 on b: a CNOT;
# - a **blockade pair** (j → i): one π-pulse on i at its moved line, after j is entangled: it flips i only in the
#   branch where j is in |1⟩. A native CNOT, 40 ns instead of 200 ns plus two pulses.
#
# Rules from what we found: a blockade target is pulsed when its partner is already entangled, with a selective
# pulse (T_SEL); any other qubit gets all its pulses while its blockade partners are still in |0⟩; the memory
# host goes last, with short pulses and the window measured in 7b, so that its memory leaves no trace.


# %%
def spanning_trees(root):
    """Every tree on all qubits: each other qubit picks a parent among its CZ or blockade partners."""
    import itertools

    def options(b):
        out = [(a, "cz") for a in range(N) if (min(a, b), max(a, b)) in COUPLED]
        return out + [(a, "blockade") for a in range(N) if (b, a) in BLOCKADE]

    others = [b for b in range(N) if b != root]
    for choice in itertools.product(*(options(b) for b in others)):
        parent = {b: c for b, c in zip(others, choice)}
        order, placed = [], {root}
        while len(placed) < N:  # place children whose parent is placed (topological order)
            new = [b for b in others if b not in placed and parent[b][0] in placed]
            if not new:
                break  # a cycle: not a tree
            for b in new:
                order.append((parent[b][0], b, parent[b][1]))
                placed.add(b)
        if len(placed) == N:
            yield order


def ghz_ops(root, edges):
    """Edges in tree order; a memory host that is a leaf goes last. Returns (ops, broken rules)."""
    partners = {
        i: {j for (a, j) in BLOCKADE if a == i} | {a for (a, j) in BLOCKADE if j == i}
        for i in range(N)
    }
    parents = {a for a, _, _ in edges}
    order = [e for e in edges if not (e[1] in HOSTS and e[1] not in parents)]
    order += [e for e in edges if e not in order]
    ops = [y_half(root)] + [y_half(b) for _, b, k in edges if k == "cz" and b not in HOSTS]
    entangled, broken = [root], 0
    for a, b, kind in order:
        if kind == "cz" and b in HOSTS:
            h = amp_for(b, np.pi / 2, T_HOST)
            ops += [pulse(b, h, F_Q[b], T=T_HOST, phase=np.pi / 2), cz(a, b), *idle(HOST_IDLE[b]),
                    pulse(b, h, F_Q[b], T=T_HOST, phase=-np.pi / 2)]  # fmt: skip
            broken += len(partners[b] & set(entangled))
        elif kind == "cz":
            # b's last pulse must find its blockade partners still in |0>
            broken += len(partners[b] & set(entangled))
            ops += [cz(a, b), y_half(b, -1)]
        else:
            ops.append(pulse(b, amp_for(b, np.pi, T_SEL), F_Q[b] + BLOCKADE[(b, a)], T=T_SEL))
        entangled.append(b)
    return ops, broken


def duration(ops):
    return sum(T_CZ if op["op"] == "cz" else op.get("duration_ns", 0) for op in ops)


plans = []
for root in range(N):
    for edges in spanning_trees(root):
        ops, broken = ghz_ops(root, edges)
        host_last = not HOSTS or any(op.get("qubit") in HOSTS for op in ops[-1:])
        plans.append(((broken, not host_last, duration(ops)), root, edges, ops))
plans.sort(key=lambda x: x[0])
print(len(plans), "trees; the best five (broken rules, memory host not last, duration ns):")
for key, root, edges, _ in plans[:5]:
    print(" ", key, "root", root, edges)
_, ROOT, EDGES, GHZ = plans[0]
res = dev.submit_task("ghz5", GHZ)
print("submitted, root", ROOT, EDGES, "→ F' =", res["score"])
step_done("ghz5 attempt")
SCORES = {"ghz5": res["score"]}

# %% [markdown]
# ## 9. The W state: hop one excitation around the hub
#
# The textbook W circuit splits the excitation along the coupled pairs with controlled rotations (three CZs per
# pair, ~2.7 µs). A transmon lab does it with the **exchange** instead: excite the hub, tune it onto a neighbour's
# frequency with its flux, and the excitation flows across at the coupling rate J; tune it back after the right
# time and a chosen fraction has moved. For the qubit the hub only reaches through the blockade, a selective
# rotation at the moved line moves the fraction, and a selective π on the hub (at its own moved line) takes the
# hub's half back. Every W phase is free (the handout: any local phases), so the hops' phases don't matter.
#
# ### 9a. The hub's frequency against flux
#
# The handout's formula f(φ) = (f_max − α)[cos²(πφ) + d² sin²(πφ)]^{1/4} + α has two unknowns besides f_max (the
# line at flux 0): α and the asymmetry d. Two spectroscopies at other fluxes fix them. First at φ = 0.1 with a
# rough guess (α = −0.2 GHz, d = 0.4), then at φ = 0.2 with the guess refined.

# %%
from scipy.optimize import brentq, least_squares

HUB = max(range(N), key=lambda q: sum(q in pr for pr in COUPLED))
NEIGH = sorted(b if a == HUB else a for a, b in COUPLED if HUB in (a, b))
BLK = sorted(j for (i, j) in BLOCKADE if i == HUB)
print("hub", HUB, "| CZ neighbours", NEIGH, "| blockade partners", BLK)
assert set(NEIGH) | set(BLK) | {HUB} == set(range(N)), (
    "this W plan needs every qubit next to the hub"
)


def f_model(phi, alpha, d, fmax=None):
    fmax = F_Q[HUB] if fmax is None else fmax
    return (fmax - alpha) * (
        np.cos(np.pi * phi) ** 2 + d**2 * np.sin(np.pi * phi) ** 2
    ) ** 0.25 + alpha


def set_flux(q, phi):
    return {"op": "set_flux", "qubit": q, "flux": float(phi)}


def line_at(phi, f_guess, half_width, step):
    """Spectroscopy of the hub at flux phi (selective π-pulse), flux back to 0 before the readout."""
    a = amp_for(HUB, np.pi, T_SEL)
    fs = f_guess + np.arange(-half_width, half_width + 1e-9, step)
    p1 = np.array([p1_from(run([set_flux(HUB, phi), pulse(HUB, a, f, T=T_SEL), set_flux(HUB, 0.0)], [HUB],
                                shots=100)[HUB], C0[HUB], C1[HUB]) for f in fs])  # fmt: skip
    k = int(np.argmax(p1))
    fine = fs[k] + np.arange(-step, step + 1e-9, step / 5)
    p2 = np.array([p1_from(run([set_flux(HUB, phi), pulse(HUB, a, f, T=T_SEL), set_flux(HUB, 0.0)], [HUB],
                                shots=100)[HUB], C0[HUB], C1[HUB]) for f in fine])  # fmt: skip
    return float(fine[int(np.argmax(p2))])


guess = (-0.2, 0.4)
F_01 = line_at(0.1, f_model(0.1, *guess), 0.08, 0.004)
d1 = least_squares(
    lambda x: [f_model(0.1, guess[0], x[0]) - F_01], [guess[1]], bounds=([0], [1])
).x[0]
F_02 = line_at(0.2, f_model(0.2, guess[0], d1), 0.06, 0.004)
fit = least_squares(lambda x: [f_model(0.1, *x) - F_01, f_model(0.2, *x) - F_02], [guess[0], d1],
                    bounds=([-0.4, 0.0], [-0.05, 1.0])).x  # fmt: skip
ALPHA_HUB, D_HUB = (float(v) for v in fit)
print(
    f"hub line at φ 0.1: {F_01:.4f} GHz, at φ 0.2: {F_02:.4f} GHz → α {ALPHA_HUB * 1e3:.0f} MHz, d {D_HUB:.3f}"
)
step_done("hub flux model")

# %% [markdown]
# ### 9b. Onto each neighbour: where, and how fast
#
# For each neighbour: the flux that puts the hub on its line (from the model), refined by a short scan where the
# excitation leaves the hub most (excite the hub, tune, wait 120 ns, tune back, read the hub); then the swap in
# time at that flux: P1(hub) = 1 − sin²(2πJt) gives J.

# %%
PHI, J = {}, {}
for c in NEIGH:
    phi0 = brentq(lambda x, fc=F_Q[c]: f_model(x, ALPHA_HUB, D_HUB) - fc, 0.0, 0.45)
    phis = phi0 + np.arange(-0.004, 0.00401, 0.0005)
    p1 = np.array([p1_from(run([x_pi(HUB), set_flux(HUB, ph), *idle(120), set_flux(HUB, 0.0)], [HUB])[HUB],
                           C0[HUB], C1[HUB]) for ph in phis])  # fmt: skip
    PHI[c] = float(phis[int(np.argmin(p1))])
    ts = np.arange(0, 301, 15.0)
    p1t = np.array([p1_from(run([x_pi(HUB), set_flux(HUB, PHI[c]), *idle(tt), set_flux(HUB, 0.0)], [HUB])[HUB],
                            C0[HUB], C1[HUB]) for tt in ts])  # fmt: skip
    best = None
    for j0 in np.linspace(0.0008, 0.004, 17):
        try:
            p, _ = curve_fit(
                lambda tt, j, a, o: o - a * np.sin(2 * np.pi * j * tt) ** 2,
                ts,
                p1t,
                p0=[j0, 0.8, 0.9],
            )
        except RuntimeError:
            continue
        err = np.sum((p[2] - p[1] * np.sin(2 * np.pi * p[0] * ts) ** 2 - p1t) ** 2)
        if best is None or err < best[1]:
            best = (p, err)
    J[c] = abs(float(best[0][0]))
    print(
        f"hub → q{c}: flux {PHI[c]:.4f} (model {phi0:.4f}), J = {J[c] * 1e3:.2f} MHz, full swap in "
        f"{1 / (4 * J[c]):.0f} ns"
    )
step_done("exchange with each neighbour")

# %% [markdown]
# ### 9c. The W circuit
#
# The hub starts with the excitation and gives away 1/5 of it, then 1/4 of what is left, 1/3, 1/2: each qubit
# ends with 1/5. A hop moves sin²(2πJt) of the hub's share; the blockade step rotates the partner by 2θ with
# sin²θ = the fraction (only where the hub holds the excitation: its line has moved), then flips the hub back
# where the partner took it.

# %%
order = NEIGH[:-1] + BLK + NEIGH[-1:]
W_OPS = [x_pi(HUB)]
for k, c in enumerate(order):
    frac = 1 / (N - k)
    if c in NEIGH:
        tt = math.asin(math.sqrt(frac)) / (2 * math.pi * J[c])
        W_OPS += [set_flux(HUB, PHI[c]), *idle(tt), set_flux(HUB, 0.0)]
    else:
        th = math.asin(math.sqrt(frac))
        W_OPS += [pulse(c, amp_for(c, 2 * th, T_SEL), F_Q[c] + BLOCKADE[(c, HUB)], T=T_SEL, phase=np.pi / 2),
                  pulse(HUB, amp_for(HUB, np.pi, T_SEL), F_Q[HUB] + BLOCKADE[(HUB, c)], T=T_SEL)]  # fmt: skip
res_w = dev.submit_task("w5", W_OPS)
SCORES["w5"] = res_w["score"]
print("order", order, f"({duration(W_OPS):.0f} ns) → F' =", res_w["score"])
step_done("w5 attempt")

# %% [markdown]
# ## 10. What it cost
#
# The Q of each step, and the score as the leaderboard would show it.

# %%
prev = 0.0
for name, q in Q_LOG:
    print(f"{name:32s} +{q - prev:6.1f}   (Q = {q:6.1f})")
    prev = q
Q = Q_LOG[-1][1]
print()
POINTS, Q0 = {"ghz5": 350, "w5": 150}, 600  # spec 7.1 / 7.2 (decided 10 Dec, 7.3b)
print(
    f"this campaign: Q = {Q:.1f}, efficiency at Q0 = {Q0}: {1 / (1 + Q / Q0):.2f}, F' = {SCORES}, "
    f"live score = {sum(POINTS[t] * f for t, f in SCORES.items()) / (1 + Q / Q0):.1f} of 500"
)

# %% [markdown]
# ## 11. Against the truth (organisers only)
#
# The only cell that reads the hidden device file: what the campaign found next to the true values.

# %%
import pathlib

import yaml

ROOT_DIR = next(
    p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "device_configs").is_dir()
)
hidden = yaml.safe_load(
    (ROOT_DIR / "device_configs" / "challenge_device.yaml").read_text(encoding="utf-8")
)["hidden"]
for q in range(N):
    t = hidden["qubits"][q]
    print(f"q{q}: f found {F_Q[q]:.5f} | f_max {t['f_max_ghz']:.4f} (+ exchange shift) | K found {KS[q]:.3f}, "
          f"true {t['drive_ghz_per_au']:.3f}")  # fmt: skip
print(
    "CZ pairs found:",
    sorted(COUPLED),
    "| true:",
    sorted(tuple(sorted(p)) for p in hidden["cz_pairs"]),
)
print("blockade found:", {k: round(v * 1e3, 1) for k, v in BLOCKADE.items() if k[0] < k[1]}, "MHz | true:",
      [(a, b, c * 1e3) for a, b, c in hidden["blockade"]])  # fmt: skip
print("memory host found:", HOSTS, {q: round(v * 1e3, 2) for q, v in CHI_G.items()}, "MHz | true:",
      hidden["memory"]["host"], hidden["memory"]["chi_ghz"] * 1e3)  # fmt: skip
th = hidden["qubits"][HUB]
print(
    f"hub q{HUB}: α found {ALPHA_HUB:.3f}, true {th['alpha_ghz']} | d found {D_HUB:.3f}, true {th['asym']}"
)
print("J found (MHz):", {c: round(v * 1e3, 2) for c, v in J.items()}, "| true:",
      [(a, b, j * 1e3) for a, b, j in hidden["exchange"]])  # fmt: skip
