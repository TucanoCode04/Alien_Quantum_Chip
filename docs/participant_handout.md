# The Alien Quantum Chip: participant handout

> A chip of alien origin has been recovered. It holds **5 qubits** that respond to microwave pulses, much like a
> superconducting processor. Nobody knows how its qubits are connected, and the labels we gave them say nothing about
> where they sit. It obeys laws no textbook describes. **Figure out how it works, then make it do what we ask.**

You operate the chip remotely, like a real lab: you send pulse sequences, it sends back raw readout data. Your score
depends on what you make the chip do (**tasks**), on how few queries you needed (**efficiency**) and, revealed only at
the end, on what you understood about it (**discovery report**).

**At a glance**
- One chip, the same for every team: 5 qubits, labels 0–4. Which qubits interact is not published.
- You send an **experiment** (operations + which qubits to read + number of shots) and get back **raw IQ points**, one
  per measured qubit per shot. There are no bits: you build your own classifier.
- Every charged query adds to your **query cost Q**, and Q shrinks your whole score: `efficiency = 1 / (1 + Q/Q0)`.
  Prices are public and quotes are free. Think before you probe.
- **Tasks:** you submit operation sequences and get a score F' between 0 and 1. Unlimited attempts, each one costs.
- **Discovery report:** what you found out about the chip, with error bars. Free, graded at the end, adds a bonus.
- The server is the only source of information: there is no offline simulator.
- The chip is open from **Saturday 12:00 to Sunday 12:00** (§8). Information, prices, quotes and your past results
  stay free at any time.

Sections: 1 Quickstart · 2 The chip · 3 Physics background · 4 Scoring · 5 Discovery report · 6 Python client ·
7 HTTP API · 8 Rules · 9 Help · 10 Optional: a real chip, Lagrange

---

## 1. Quickstart: your first experiment in 10 minutes

You need the server URL, your team's API key, and Python ≥ 3.9 with NumPy and Matplotlib
(`pip install numpy matplotlib`).

- **The server:** `https://5-222-75-217.sslip.io`. If that name ever stops working, the same server also answers at
  `https://5-222-75-217.nip.io`.
- **Your API key:** the organisers hand it to your team in person at the start.

**1. Get the client**, one file that only needs NumPy. Save it next to your code:

```bash
curl -O https://5-222-75-217.sslip.io/client/qhack_client.py
curl -O https://5-222-75-217.sslip.io/client/rabi_sweep.py
curl -O https://5-222-75-217.sslip.io/client/rabi_sweep.ipynb
curl -O https://5-222-75-217.sslip.io/client/participant_handout.md   # this handout
```

(Windows PowerShell: `curl.exe -O ...`; or open those addresses in a browser and save the page.)
`https://5-222-75-217.sslip.io/` shows the live leaderboard and `https://5-222-75-217.sslip.io/docs` is an interactive console for the API.

**2. Put the URL and your key in environment variables**, so the key never ends up in a notebook you share:

```bash
export QHACK_URL=https://5-222-75-217.sslip.io
export QHACK_API_KEY=<your-key>
```

PowerShell: `$env:QHACK_URL = "https://5-222-75-217.sslip.io"; $env:QHACK_API_KEY = "<your-key>"`. Or pass them directly:
`Device(url, key)`.

**In a Jupyter notebook**, an `export` in another terminal does not reach the notebook's kernel: set them in the
notebook instead, in a cell you don't share:

```py
import os

os.environ["QHACK_URL"] = "https://5-222-75-217.sslip.io"
os.environ["QHACK_API_KEY"] = "<your-key>"
```

**3. Run an experiment**, in a Python session you keep open for step 4 (a Jupyter notebook, or `python -i`):

```python
from qhack_client import Device, pulse

dev = Device()  # reads QHACK_URL and QHACK_API_KEY
info = dev.info()  # free: what you may know about the chip
print(info["name"], info["approx_frequencies_ghz"])

f0 = info["approx_frequencies_ghz"][0]
ops = [pulse(0, amplitude=0.2, frequency_ghz=f0, duration_ns=40)]
print(dev.quote(ops, measure=[0], shots=200))  # free: what it would cost
res = dev.run(ops, measure=[0], shots=200)  # charged: prints its cost and your new Q
print(res.iq.shape)  # (1, 200): one IQ point per shot, as a complex number
print(dev.status())  # your query cost Q, efficiency, best scores and live score
```

**4. Look at the data** (in a new script, first download it again for free: `res = dev.result(1)`, where 1 is the
query number that `run` printed):

```python
import matplotlib.pyplot as plt

plt.scatter(res[0].real, res[0].imag, s=4)
plt.xlabel("I")
plt.ylabel("Q")
plt.show()
```

`python rabi_sweep.py --help` shows a complete example: it sweeps the amplitude of a pulse, prices the whole sweep
first, asks before spending and plots the raw IQ data. `rabi_sweep.ipynb` is the same example as a Jupyter notebook,
one step per cell.

---

## 2. The chip

### 2.1 What is known

| | |
|---|---|
| Qubits | 5, labels 0–4. The labels are scrambled: they say nothing about where a qubit sits |
| Layout | Not published: which qubits interact is for you to find out |
| Start of every shot | All qubits in \|0⟩, every flux at 0 |
| Frequencies | `GET /device` gives the 0→1 frequency of each qubit at flux 0, only approximately |
| Two-qubit gate | `cz`, accepted on any pair of qubits |
| Readout | At the end of the sequence, in the Z basis, as raw IQ points |
| Shots | 1 to 2000 per experiment, your choice |
| Calibration reports | Noisy readings of standard parameters, for a fee (§2.5) |

`GET /device` (`dev.info()`) also lists the tasks, the nominal CZ duration and the parameters you can buy.

### 2.2 Operations

An experiment is a list of operations, applied **one after another** in the order given, followed by the readout.

| Operation | JSON | Client | Notes |
|---|---|---|---|
| Set flux | `{"op": "set_flux", "qubit": 2, "flux": 0.1}` | `set_flux(2, 0.1)` | −0.5 to 0.5 (a.u.). Tunes the qubit's frequency. Instant; stays until you change it |
| Pulse | `{"op": "pulse", "qubit": 0, "amplitude": 0.3, "frequency_ghz": 5.1, "duration_ns": 40, "phase_rad": 0, "drag": 0}` | `pulse(0, 0.3, 5.1, 40)` | Gaussian drive. Amplitude −1 to 1 in hardware units (not an angle); absolute frequency in GHz; duration 0.5 to 1000 ns; phase 0 = X axis, π/2 = Y axis; DRAG coefficient −5 to 5 |
| CZ | `{"op": "cz", "qubits": [a, b]}` | `cz(a, b)` | Any two distinct qubits `a`, `b`. Optional `"duration_ns"`, up to 1000 ns; default: the nominal duration from `/device` |
| Idle | `{"op": "idle", "duration_ns": 1000}` | `idle(1000)` | All qubits evolve freely |

Client helpers: `set_flux(qubit, flux)`, `pulse(qubit, amplitude, frequency_ghz, duration_ns, phase_rad=0.0,
drag=0.0)`, `cz(a, b, duration_ns=None)`, `idle(duration_ns)`.

At most 500 operations per experiment, lasting at most 200 µs (200 000 ns) in total. Every number must be finite: NaN
or infinity is refused, for free. Pulses, CZs and idles take time
(flux changes take none; a CZ without `"duration_ns"` lasts the nominal duration), and the price counts it (§4.2):
pulses and CZs fully, idles at 1/50. The server also needs time to simulate them: an experiment whose answer would
take more than 120 s is refused, for free (§7, "How long an answer takes").

### 2.3 An experiment

```json
{
  "operations": [
    {"op": "pulse", "qubit": a, "amplitude": 0.3, "frequency_ghz": 5.1, "duration_ns": 40},
    {"op": "cz", "qubits": [a, b]},
    {"op": "idle", "duration_ns": 100}
  ],
  "measure": [a, b],
  "shots": 500
}
```

`a` and `b` stand for two qubit numbers of your choice.

`measure` lists the qubits to read out: at least one, each once. Qubits you don't measure still evolve; you just don't
see them. Each extra measured qubit adds 25 % to the price of reading one qubit (§4.2).

### 2.4 Readout: raw IQ points

For each measured qubit and each shot you get one point (I, Q) in the IQ plane. The answer looks like
`{"qubits": [a, b], "i": [[...], [...]], "q": [[...], [...]]}`: `i[k][s]` and `q[k][s]` belong to qubit `qubits[k]` in
shot `s`. The client turns it into `res.iq`, a complex NumPy array of shape (measured qubits, shots); `res[2]` is the
row of qubit 2.

All measured qubits are read in the same shot, so column `s` is one snapshot of the whole chip: correlations between
qubits are in the data. Telling |0⟩ from |1⟩ is up to your classifier. To measure along X or Y, rotate first with
your own pulses. (I and Q are the two quadratures of the readout signal: nothing to do with your query cost Q.)

### 2.5 Calibration reports

`POST /calibration` (`dev.calibration("q2.t1_us")`) sells a noisy reading of one standard parameter, with its
uncertainty, for 3 units of query cost. `GET /device` lists what is on sale: standard quantities only.

### 2.6 Tasks

`GET /device` lists the tasks:

| Task | Goal | Points P_t |
|---|---|---|
| `ghz5` | Prepare the 5-qubit GHZ state (\|00000⟩ + e^{iφ}\|11111⟩)/√2, with any phase φ, at the highest fidelity | 350 |
| `w5` | Prepare the 5-qubit W state (\|10000⟩ + \|01000⟩ + \|00100⟩ + \|00010⟩ + \|00001⟩)/√5, with any phase on each term, at the highest fidelity | 150 |

You submit only operations, no readout, with the same limits as an experiment: `dev.submit_task("ghz5", ops)`. The
server applies them to the true chip and computes the fidelity F between the state ρ they prepare and the target,
exactly, without shot noise: ρ is the exact density matrix, every source of noise on the chip averaged in, as if
you ran infinitely many shots, so the same submission always gets the same score. The answer is your score F'
(§4.1). Attempts are unlimited, per task; each one costs 5 units, and your best score on each task counts.

**Any local phases are accepted**, since each qubit's frame is yours to choose: a Z rotation on any qubit doesn't
change your score. For `ghz5` that leaves one relative phase: F = the maximum over φ of ⟨GHZ_φ|ρ|GHZ_φ⟩, with
|GHZ_φ⟩ = (|00000⟩ + e^{iφ}|11111⟩)/√2. For `w5`, F = the maximum over φ_0 … φ_4 of ⟨W_φ|ρ|W_φ⟩, with
|W_φ⟩ = Σ_k e^{iφ_k} |0…1_k…0⟩ / √5 (qubit k in |1⟩, the others in |0⟩).

---

## 3. Physics background

The conventions of the chip: what each operation does, in standard notation. Every number in it (frequencies,
anharmonicities, drive strengths, coherence times, readout clouds) is for you to measure. ħ = 1; times in ns,
frequencies in GHz, angular frequencies ω = 2πf in rad/ns.

### 3.1 The qubits

Each qubit is a flux-tunable **transmon**: a weakly anharmonic oscillator with levels |0⟩, |1⟩, |2⟩, …, of which
|0⟩ and |1⟩ are the qubit. Its 1→2 transition lies below the 0→1 one by the anharmonicity |α| (α < 0). Every shot
starts with all qubits in |0⟩, every flux at 0, at time t = 0.

**Flux.** `set_flux(q, φ)`, φ in [−0.5, 0.5], sets qubit q's 0→1 frequency instantly (an ideal, sudden step) as for
an asymmetric SQUID:

```
f_q(φ) = (f_max,q − α_q) · [cos²(πφ) + d_q² sin²(πφ)]^(1/4) + α_q
```

so the frequency is highest at φ = 0 (the value `GET /device` gives approximately), only goes down as |φ| grows,
and is symmetric in φ. The asymmetry d_q (0 < d_q < 1) sets how far down it goes. The flux stays until you change
it; the anharmonicity does not change with flux.

**Interactions.** As on real hardware, qubits that share a coupler interact (for example, they exchange an excitation
when tuned close to resonance). Which pairs are coupled is not published.

### 3.2 Pulses

`pulse(q, amplitude, frequency_ghz, duration_ns, phase_rad, drag)` drives qubit q only, for T = `duration_ns`, with
a **lifted Gaussian** envelope (peak 1, zero at both ends, σ = T/4):

```
g(τ) = [exp(−(τ − T/2)² / (2σ²)) − e0] / (1 − e0),   e0 = exp(−(T/2)² / (2σ²)),   0 ≤ τ ≤ T
```

and the complex envelope, with **DRAG** on the quadrature (`drag` in ns, the coefficient of the derivative):

```
E(τ) = 2π · K_q · amplitude · [ g(τ) + i · drag · dg/dτ ]
```

`K_q` (GHz per amplitude unit) is the qubit's drive strength: the amplitude is in hardware units, and how much
rotation one unit gives is for you to calibrate, qubit by qubit. In the rotating-wave approximation the drive adds to
the Hamiltonian

```
H_d(t) = ½ [ E(τ) e^{−i(2π f_d t − phase_rad)} b_q† + h.c. ]      (lab frame, b_q the qubit's lowering operator)
```

with f_d = `frequency_ghz` and **t the time since the start of the shot** (τ = t − the pulse's start). So:
- on resonance, phase 0 rotates about +X and π/2 about +Y, in the frame of a qubit rotating at the drive frequency;
- each drive frequency is a phase-continuous oscillator: two pulses at the same frequency keep a fixed phase
  relation, whatever happens in between. Phases relative to a qubit (virtual Z, frame tracking) are yours to manage;
- **the sign**: in the frame of a drive at f_d, a free qubit at f_q evolves under 2π (f_q − f_d) |1⟩⟨1|, so its
  Bloch vector turns clockwise about +Z (seen from +Z) when f_q > f_d. A later pulse at the same f_d therefore
  acts as if its `phase_rad` were **higher** by 2π (f_q − f_d) Δt, with Δt the time between the two pulses' starts.
  To keep following a qubit at f_q while driving at f_d, lower each pulse's `phase_rad` by 2π (f_q − f_d) t;
- ∫ 2π K_q · amplitude · g dτ = π is a π-pulse on 0→1, if the drive is resonant and the other levels are ignored.

During a pulse every qubit keeps evolving freely (and decohering); only qubit q is driven.

### 3.3 CZ

`cz(a, b, duration_ns)` lasts T (the nominal duration from `GET /device` if omitted) and is modelled as

```
free evolution for T/2  →  an instant conditional phase  →  free evolution for T/2
```

The conditional phase multiplies every state with **a and b both in |1⟩** by e^{iθ}, θ = π · T / T_nominal (states
with a or b in |2⟩ are untouched). Only **coupled pairs** get it; on any other pair a CZ is accepted, costs the same,
and is just free evolution for T. Any other phase picked up during T (from detunings, from interactions) comes on
top of θ.

### 3.4 Idle and decoherence

`idle(T)`: free evolution of every qubit for T. At all times (pulses, CZs, idles) each qubit decoheres as in a
Lindblad master equation with

```
L_1 = √(1/T1) · b               (energy relaxation)
L_φ = √(2Γ_φ) · b†b,   Γ_φ = 1/T2 − 1/(2 T1)    (pure dephasing)
```

so a 0–1 coherence decays at 1/T2 (Ramsey T2) and |1⟩ relaxes at 1/T1. T1 and T2 are per qubit, in µs in the
calibration reports.

### 3.5 Readout

At the end, every measured qubit is projected on its levels, in the same shot (so correlations are kept). Each
outcome level ℓ of qubit q gives one IQ point from a 2D Gaussian around a centre c_q[ℓ] (a point in the IQ plane),
with the same spread σ_q in I and Q. The centres and spreads differ per qubit and are not published: calibrate
your own classifier (e.g. prepare |0⟩ and |1⟩ and look at the clouds).

---

## 4. Scoring

### 4.1 Tasks: the score F'

```
F'_t        = max(0, (F_t − F_base,t) / (1 − F_base,t))
task_points = Σ_t  P_t × F'_t
```

- `F_t`: the fidelity of your best attempt at task t.
- `F_base,t`: the fidelity that the obvious textbook circuit reaches on this chip. It is not published. Doing no
  better than the textbook circuit, or than submitting no operations at all, scores 0; a perfect state scores 1.
- You only ever see F' (with 3 decimals), never F.

### 4.2 Query cost and efficiency

```
live_score = task_points × efficiency
efficiency = 1 / (1 + Q / Q0)        Q0 = 600
Q          = the sum of the costs of all your charged queries
```

| Query | Cost |
|---|---|
| Experiment | `max(shots / 500, 0.2) × (1 + T / 1000 ns) × (1 + 0.25 × (measured qubits − 1))`, where `T = (pulse and CZ durations) + 0.02 × (idle durations)` |
| Calibration report | 3 |
| Task attempt | 5 |
| Everything else: quotes, device info, status, history, downloading a result again, leaderboard, discovery report | free |

For example: 500 shots on one qubit after a 40 ns pulse cost 1 × 1.04 × 1 = 1.04. With 2000 shots on all 5 qubits
after 5 µs of pulses and CZs: 4 × 6 × 2 = 48. Waiting is 50 times cheaper than driving: a 100 µs idle counts as 2 µs,
so it multiplies the cost by 3. Below 100 shots the price stops going down (the 0.2 floor).

- `GET /pricing` always has the current constants (Q0 included), and `dev.quote(...)` prices any experiment for free,
  after checking it exactly like a run would: what a run would reject gets the same error.
- Rejected requests and server errors are never charged.
- The penalty multiplies everything: spending Q0 = 600 halves your score. Two teams with the same task points, one at
  Q = 300 and one at Q = 1200, end with efficiencies 0.67 and 0.33: the first scores twice as much.
- Each team has a safety cap on Q (currently 5000) that protects the server. It is not a budget to plan around: at
  Q = 5000 your efficiency is already 0.11. Charged queries beyond it are refused (HTTP 402): talk to the organisers.

### 4.3 Final score

```
final_score = live_score + law_bonus
```

- `law_bonus` comes from your discovery report (§5), graded after the end. It is worth up to 175 points (35 % of the
  500 task points) and is **not** multiplied by efficiency: the experiments behind it were already paid for in Q.
- The live leaderboard shows `live_score` only. The law bonus is revealed at the end, and **it can change the
  ranking**: understanding the chip is worth as much as scoring on it.
- Ties are broken by the lower Q.
- **What a discovery is worth.** The effects you report (§5) are half of the bonus, 87.5 points. A hidden effect found
  and characterised correctly (the right qubits, a model, its parameters with honest error bars) is worth roughly
  **7 to 20 points**. Compare that with what the experiments cost you: at Q = 150, spending 30 more Q lowers a live
  score of 280 by about 11 points. One hidden effect found usually pays for it, so a high F' is no reason to stop
  exploring.

---

## 5. The discovery report

Tell us what you found out about the chip. Submitting is free and only your **latest** report counts, so send one
early and update it as you learn more. It is graded only after the end.

```json
{
  "estimates": {
    "q0.t1_us": {"value": 40.0, "uncertainty": 3.0}
  },
  "claims": {
    "coupled_pairs": [[1, 2]],
    "effects": [
      {
        "qubits": [4],
        "type": "dephasing",
        "condition": "when it shows up (free text)",
        "description": "what you observe, and the physical model you propose (a Hamiltonian term if you can)",
        "parameters": {"some_rate_mhz": {"value": 1.0, "uncertainty": 0.2}},
        "evidence": [12, 57]
      }
    ]
  }
}
```

- **`estimates`**: numbers with error bars. Use `q<k>.freq_ghz` (0→1 frequency at flux 0), `q<k>.t1_us`,
  `q<k>.t2_us` (Ramsey decay time) and the names of the calibration parameters in `GET /device`. Only these names
  are accepted (a report with another name is refused, with a message saying so), and there are deliberately few:
  any other number you measured goes in the `parameters` of the effect it belongs to, where it is graded with that
  effect, and anything an estimate can't capture is an effect.
- **`coupled_pairs`**: the pairs on which CZ entangles, and only those. Any other interaction between qubits, of
  whatever kind, is an effect.
- **`effects`**: everything else you found, one entry per effect:
  - `qubits`: the qubits involved;
  - `type`: one of `crosstalk`, `dephasing`, `extra_decay`, `frequency_shift`, `leakage`, `readout`, `other`;
  - `condition` and `description`: free text;
  - `parameters`: the numbers that characterise it, each with an uncertainty, its name ending with its unit
    (`_ghz`, `_mhz`, `_khz`, `_hz`, `_s`, `_ms`, `_us` or `_ns`);
  - `evidence`: the query numbers of the experiments that show it.

How it is graded:
- A correct claim earns points and a wrong one costs points: don't claim what your data doesn't support.
- Textbook facts earn nothing as effects, at best: T1, the published frequencies being approximate, drives of
  different strength. Claimed as an effect, one can also match no real effect and cost like any wrong claim. T1,
  T2 and the frequencies belong in `estimates`; numbers with no estimate name, such as drive strengths, can stay
  out of the report. The effects that score are the ones a textbook would not predict (§4.3: roughly 7 to 20
  points each).
- Estimates are graded on accuracy **and** on the honesty of the error bar: a wrong value with a tiny error bar costs
  more than the same value with an honest one, and a huge error bar earns little.
- An effect counts for a real effect of the chip when its `type` fits that effect (some fit more than one type: any
  of them is right) and its `qubits` overlap the effect's: at least half of all the qubits in the two lists are in
  both. The closer the qubits match, the more it earns. Each real effect counts once: a second entry for it, or an
  entry that matches no real effect, is a wrong claim.
- An effect's parameters add to what it earns. Each true parameter of the effect is compared with one of yours of
  the same kind (a frequency with a frequency, a time with a time) whose name has a word in common with its own,
  the one with the most, and scored like an estimate: name each one for what it is, in plain words, and give only
  those you trust. One without a unit at the end of its name, or with no word in common with a true parameter,
  isn't graded.
- The organisers read `condition` and `description`, and may adjust a grade by hand.
- The organisers may read your query log to check a claim.

```python
ack = dev.submit_discovery(
    estimates={"q0.t1_us": (40.0, 3.0)},  # (value, uncertainty)
    claims={"coupled_pairs": [[1, 2]], "effects": []},
)
print(ack)  # {'status': 'received', 'n_estimates': 1, 'n_claims': 1}
```

`n_claims` counts the coupled pairs and the effects. The server checks the format when you send a report: one in
the wrong format is refused (HTTP 422, free) with the fields at fault, and your previous report stays. At most 100
estimates, 20 coupled pairs and 30 effects; per effect, at most 10 parameters, 50 query numbers of evidence and 2000
characters in `condition` and in `description`. Numbers must be finite.

---

## 6. Python client

`qhack_client.py` is one file: Python ≥ 3.9 and NumPy. Every method talks to the server.

| | Method | Returns |
|---|---|---|
| free | `info()` | public chip facts (`GET /device`) |
| free | `pricing()` | the cost formula, its constants and Q0 |
| free | `quote(ops, measure, shots)` | the cost of an experiment |
| free | `quote_time(ops, measure, shots)` | how many seconds its answer takes, from when its simulation starts (§7) |
| **charged** | `run(ops, measure, shots)` | a `Result` (below) |
| free | `result(n)` | the data of your experiment number n again: identical IQ points (`.cost` is `None`) |
| free | `history(after=0)` | your queries, oldest first: request, cost, status, and the result of calibrations and task attempts (experiments: `"result": null`, use `result(n)`) |
| free | `last_queries(n=5)` | your n latest queries, oldest first, including those still running (`"status": "pending"`) |
| **charged** | `calibration(parameter)` | `{"report": {"parameter", "value", "uncertainty"}, ...}` |
| **charged** | `submit_task(task_id, ops)` | `{"score": F', "best_score": ..., ...}` |
| free | `submit_discovery(estimates, claims)` | an acknowledgement |
| free | `status()` | Q, efficiency, best scores, live score, and the event's start and end |
| free | `leaderboard()` | the live ranking |

A `Result` has `.iq` (complex array, shape (measured qubits, shots)), `.i` and `.q` (its real and imaginary parts),
`.qubits`, `.shots`, `.query_number`, `.cost` and `.query_cost_total`; `res[k]` is the row of qubit k. Operations are
plain dictionaries made by `pulse`, `set_flux`, `cz` and `idle` (§2.2); NumPy numbers are fine.

```python
from qhack_client import cz, idle, pulse, set_flux

ops = [set_flux(1, 0.05), pulse(1, 0.4, 5.3, 40), cz(1, 2), idle(500)]
res = dev.run(ops, measure=[1, 2], shots=500)
print(res.qubits, res.shots, res.query_number, res.cost)  # [1, 2] 500 ...
iq_1 = res[1]  # complex IQ points of qubit 1, one per shot
again = dev.result(res.query_number)  # the same data, free
print(dev.history()[-1]["request"]["shots"])  # 500

report = dev.calibration("q0.t1_us")  # 3 units
attempt = dev.submit_task("ghz5", ops)  # 5 units
print(report["report"], attempt["score"], attempt["best_score"])
```

Safety built into the client:
- **A charged call whose answer is lost is never retried**, because it may already have run and been charged. You
  get a `ConnectionLost` error; then look at `dev.last_queries()`: `pending` means it is still running (look again
  later), `ok` means it is done, and `dev.result(n)` downloads an experiment's result for free.
- "Too many requests" (HTTP 429) is never charged: the client waits and retries by itself, for up to a minute.
- NaN or infinite values raise `ValueError` before anything is sent.
- Errors from the server raise `QHackError`, with `.status` (the HTTP code) and `.detail` (what was wrong).
- The client prints one line per charged call (cost and new Q); `Device(verbose=False)` turns it off.

---

## 7. HTTP API

Any language works: it is plain JSON over HTTPS. Team endpoints need the header `X-API-Key: <your-key>`.
`https://5-222-75-217.sslip.io/docs` is an interactive console (click **Authorize** and paste your key).

| Endpoint | Key | Cost | What it does |
|---|---|---|---|
| `GET /health` | | free | is the server up? |
| `GET /pricing` | | free | the cost formula, its constants and Q0 |
| `GET /leaderboard` | | free | the live ranking: rank, team, live score, best scores, Q |
| `GET /client/qhack_client.py` | | free | the Python client (also its example: `/client/rabi_sweep.py`, `/client/rabi_sweep.ipynb`, and this handout: `/client/participant_handout.md`) |
| `GET /device` | ✓ | free | public chip facts: approximate frequencies, nominal CZ duration, calibration parameters, tasks |
| `POST /experiments/quote` | ✓ | free | experiment → `{"cost", "seconds"}`: its price, and how long its answer takes |
| `POST /experiments` | ✓ | charged | experiment → `{"query_number", "cost", "query_cost_total", "result"}` |
| `GET /experiments?after=0&limit=100` | ✓ | free | your history, oldest first, at most 100 per page (`after` = last number you have). Experiments have `"result": null`: their data is at `/result`. A query still running has `"status": "pending"` |
| `GET /experiments/{n}/result` | ✓ | free | the data of your experiment n again: identical IQ points (410 if the simulator was updated since: run it again) |
| `POST /calibration` | ✓ | 3 | `{"parameter"}` → `{..., "report": {"parameter", "value", "uncertainty"}}` |
| `POST /submissions/task` | ✓ | 5 | `{"task_id", "operations"}` → `{..., "task_id", "score", "best_score"}` |
| `POST /submissions/discovery` | ✓ | free | `{"estimates", "claims"}` → `{"status", "n_estimates", "n_claims"}` |
| `GET /status` | ✓ | free | `{"team", "query_cost_total", "efficiency", "queries", "query_cost_cap", "best_scores", "live_score"}` |

Each charged query of your team gets the next **query number** (1, 2, 3...), shown in the answer and in the history.
Times in the history (`created_at`) are UTC.

```bash
curl -s "$QHACK_URL/device" -H "X-API-Key: $QHACK_API_KEY"
curl -s -X POST "$QHACK_URL/experiments" \
  -H "X-API-Key: $QHACK_API_KEY" -H "Content-Type: application/json" \
  -d '{"operations": [{"op": "pulse", "qubit": 0, "amplitude": 0.3, "frequency_ghz": 5.1, "duration_ns": 40}], "measure": [0], "shots": 100}'
curl -s "$QHACK_URL/experiments?after=0" -H "X-API-Key: $QHACK_API_KEY"
```

| HTTP code | Meaning | Charged? |
|---|---|---|
| 400 | Well-formed but impossible, e.g. a qubit that doesn't exist, a sequence longer than 200 µs or too long to simulate, or an unknown task | no |
| 401 | Missing or wrong API key | no |
| 402 | Your team reached its safety cap: talk to the organisers | no |
| 403 | Outside the event's hours: the chip opens on Saturday at 12:00 and closes on Sunday at 12:00 (§8) | no |
| 404 | No such query or file | no |
| 413 | Request body over 512 kB | no |
| 422 | Malformed request: the message says which field | no |
| 429 | Too many requests per minute, or too many at once (below): wait a little and try again | no |
| 500 | Internal error | no |
| 502, 503, 504 | A proxy in front of the server gave up: a charged request may still have run, so check your history before retrying | maybe |

Rate limits per team, currently: about 120 requests per minute that run the simulator (experiments, results,
calibrations, task attempts), at most 8 of them at the same time, and 600 per minute for the other endpoints that need
your key. The chip is shared fairly: when several teams are waiting, it serves first the team that has used the least
computing time so far. Sending many requests in parallel doesn't get you more than your share while others wait.

**How long an answer takes.** Every request that simulates (an experiment, a result downloaded again, a calibration
report, a task attempt) has a time, computed only from what you send: its operations and their durations and
settings, the kind of request. Its answer comes when that time is up, counted from when its simulation starts (after
any wait for a free worker), however quickly the simulation ended: so the time of an answer tells you nothing about
the chip, and neither does your query's `pending` status in the history. `dev.quote_time(...)` gives it for an
experiment, for free (`"seconds"` in `POST /experiments/quote`); the same operations in a task attempt take a little
longer. An experiment or a task attempt whose time is above 120 s is refused before it is charged (HTTP 400, "too long
to simulate"): split it into shorter ones. Long pulses take the most time. A worker takes your next request only
once your previous answer from it is due (other teams use it meanwhile), so sending many requests at once doesn't
make them faster.

---

## 8. Rules

- AI tools of any kind are allowed.
- One API key per team. Don't share it with other teams, and don't share your data or findings either.
- Every query is logged with your team. The organisers may read your query log, for instance to check your discovery
  report.
- Use only the documented API. Don't overload or attack the server: abuse means disqualification.
- The chip is a black box: we don't answer questions about its physics. The data is the only source.
- **The chip is open from Saturday 12 December, 12:00, to Sunday 13 December, 12:00** (Italian time, UTC+1).
  Outside those hours the server refuses experiments, calibration reports, task attempts and discovery reports
  (HTTP 403). Everything free keeps working: you can set up before the start and download your results after the
  end. The last discovery report sent before the end is the one graded.
- **Sunday 13 December, 12:00–14:00:** solution presentations; the semifinalists are announced at 14:00.

---

## 9. Help

Questions, problems, announcements: our Discord (the invite was shared at the event). After the event: https://github.com/TucanoCode04/Alien_Quantum_Chip/issues.

- **The server doesn't answer:** try again after 2 minutes (also at the backup name,
  `https://5-222-75-217.nip.io`), then write to us on Discord.
- **Something seems wrong with the server** (not with the chip!): tell us on Discord.

---

## 10. Optional: a real chip, Lagrange

Once you have a GHZ circuit for the alien chip, you can try the same circuit on a real one: **Lagrange**, the 5-qubit
IQM Spark computer of the LINKS Foundation in Turin, and measure the fidelity it reaches there. It is **separate from
the challenge**: it costs you no query units, counts for nothing in your score, and tells you nothing about the alien
chip. It uses the Lagrange account your team already has from QuTOHack.

- Bookings: https://dashboard.quantum.linksfoundation.com/
- Machine status: https://status.quantum.linksfoundation.com/
- IQM client documentation: https://docs.meetiqm.com/iqm-client/readme.html
- Examples: https://gitlab.linksfoundation.com/links-iqm-spark/examples

**1. Install the clients and log in** (in a notebook cell; Python 3.12):

```py
%pip install uv --quiet
!uv pip install "iqm-client[qiskit]==33.0.4" matplotlib --quiet
!uv pip install lagrangeclient --index-url https://gitlab.linksfoundation.com/api/v4/projects/1709/packages/pypi/simple
!lagrangeclient
```

`lagrangeclient` logs you in with your Lagrange account and saves your access token to `tokens.json`. It also
prints the token: **don't share a notebook that still shows that output** (clear it first).

**2. Connect to Lagrange:**

```py
import os

import numpy as np
from iqm.qiskit_iqm import IQMProvider
from qiskit import QuantumCircuit, transpile

os.environ["IQM_TOKENS_FILE"] = "./tokens.json"
provider = IQMProvider("https://spark.quantum.linksfoundation.com/", quantum_computer="default")
backend = provider.get_backend()
```

**3. Your GHZ circuit and its fidelity.** Write the circuit behind your `ghz5` solution at gate level, in `my_ghz`
(below, the textbook circuit as a placeholder). Lagrange's qubits are not the alien chip's: Qiskit maps your circuit
onto its own qubits and gates. The fidelity to a GHZ state, with any phase φ as in the task, is

```
F = (P(00000) + P(11111)) / 2 + C / 2
```

with the populations from a plain readout, and the coherence C from parity oscillations: rotate every qubit by
Rz(−φ) then H before the readout, and the parity (+1 for an even number of 1s, −1 for odd) oscillates as C·cos(5φ + θ).

```py
N = 5


def my_ghz():
    qc = QuantumCircuit(N)
    qc.h(0)
    for k in range(1, N):
        qc.cx(0, k)  # replace with your own circuit
    return qc


def readout(phi=None):
    qc = my_ghz()
    if phi is not None:  # for the parity: measure each qubit along cos(phi) X + sin(phi) Y
        for k in range(N):
            qc.rz(-phi, k)
            qc.h(k)
    qc.measure_all()
    return qc


phis = 2 * np.pi * np.arange(8) / (8 * N)  # 5 phi covers one period in 8 steps
shots = 2000
job = backend.run(
    transpile([readout()] + [readout(phi) for phi in phis], backend=backend), shots=shots
)
print(job.job_id())
counts = job.result().get_counts()

populations = (counts[0].get("0" * N, 0) + counts[0].get("1" * N, 0)) / shots
parity = np.array([sum(n * (-1) ** b.count("1") for b, n in c.items()) / shots for c in counts[1:]])
coherence = 2 * abs(
    np.mean(parity * np.exp(1j * N * phis))
)  # the amplitude C of C cos(5 phi + theta)
print(
    f"populations {populations:.3f}  coherence {coherence:.3f}  fidelity {(populations + coherence) / 2:.3f}"
)
```

The difference from the alien chip: Lagrange takes gate-level circuits (Qiskit compiles them to its native gates) and
returns counts, already classified; the alien chip takes pulses and returns raw IQ points.
