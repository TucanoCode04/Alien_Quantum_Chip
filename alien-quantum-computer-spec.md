# The Alien Quantum Chip: Hackathon Challenge Spec

> Single source of truth for the challenge design. Status: **design agreed, building**. **[TBD]** = open decision.
> This file contains the **secret** hidden laws (§5). The repo must stay **private**.
> How it's built: [`PLAN.md`](PLAN.md) · Platform owner's guide: [`HANDOFF.md`](HANDOFF.md).
>
> History: this merges the original "alien quantum computer" spec (Dec 2–3) with the "mystery quantum device" design (Dec 7). The old version is in git history.

---

## 1. Goal

Build a quantum hackathon challenge that **cannot be easily solved with AI**.

- Teams **may use AI** (writing analysis code, fitting, plotting), but **it can't win on its own**.
- The device is a **black box on our server**, simulated from scratch. Participants never see code or parameters. **The server is the only source of information**: no sandbox, no local mock.
- The device works like a **real quantum lab** (textbooks help you *operate* it), but obeys **hidden laws that no textbook lists** (so an AI's checklist of "known effects" fails).
- **Reverse-engineering is the challenge itself**, and the score **heavily rewards using few queries**.
- Everything is **quantum**, grounded in real physics and current research.

## 2. Story (public)

> A chip of alien origin has been recovered. It holds **5 qubits** that respond to microwave pulses, much like a superconducting processor. Nobody knows how its qubits are connected, and the labels we gave them say nothing about where they sit. It obeys laws no textbook describes. **Figure out how it works, then make it do what we ask.**

## 3. Device specification (public: what teams are told)

All teams face the **same device** with the **same hidden laws and parameters**. A live leaderboard removes any incentive to share findings.

| Property | Value |
|---|---|
| Qubits | **5** (labels 0–4, **scrambled** relative to the physical layout) |
| Layout | **Not published.** Which qubits interact must be discovered |
| Initial state | All qubits in \|0⟩, flux 0, at the start of every shot |
| Frequencies | **Only approximate** values published, so spectroscopy is the first job |
| Controls | `set_flux` (tune a qubit's frequency, a.u.) · `pulse` (Gaussian drive: **amplitude in hardware units**, absolute frequency, phase, duration, DRAG) · `cz` (accepted on **any** pair) · `idle` |
| Readout | **Raw IQ points**: one (I, Q) point per measured qubit per shot, all measured qubits in the same shot. No bits: teams build their own classifier. Z-basis only |
| Shots | Chosen by the team, ≤ 2000 per query |
| Query cost | Every query adds to the team's **query cost Q** (§7) |
| Calibration reports | A noisy reading of one *standard* parameter (e.g. a T1) can be bought for a small query cost |
| Submissions | Unlimited attempts per task, each costs query units; returns the score F' |

Request/response formats: see the API (`/docs`) and `src/qhack/contracts/`.

### Why IQ readout (and not parity)
The original spec used parity-only readout. We switched to **raw IQ**: it's what real labs actually get, it forces teams to build and understand their own classifier, and it hides physics in plain sight (a faint extra cloud, streaks, shifting clouds). The mystery comes from the hidden laws, not from a veil on the readout.

## 4. What makes it hard to "just ask the AI"

| # | Layer | Effect |
|---|---|---|
| 1 | Black box on our server | The answer only exists in the data |
| 2 | Finite, noisy shot data | Everything is statistics |
| 3 | Query cost in the score | Brute force wrecks the score: experiments must be designed |
| 4 | Raw IQ readout | Teams build their own state classifier |
| 5 | Amplitude in hardware units | π-pulses must be calibrated (Rabi) |
| 6 | Approximate frequencies | Spectroscopy first |
| 7 | Hidden layout, scrambled labels | Even the chip geometry is unknown |
| 8 | Z-only readout | X/Y measurements need the team's own imperfect pulses |
| 9 | **Hidden laws not in any textbook** (§5) | The AI's "known effects" checklist finds the easy stuff and then fails |
| 10 | Textbook-baseline scoring (§7) | Points only for beating the circuit that ignores the hidden laws |

The layers depend on each other: spectroscopy → readout classifier → pulse calibration → coherence → hidden laws → tasks. No step can be skipped.

---

## 5. Hidden laws (SECRET)

**Design principle:** a real lab, with physics that isn't in the textbook. Each alien law must be:
- **physically consistent** (a real Hamiltonian / Lindblad term: explainable in proper QM language),
- **not on any standard anomaly list**,
- **discoverable only from the data**,
- **relevant to the tasks** (ignoring it costs points).

On top of the alien laws, 1–2 **realistic anomalies** give the AI checklist some **easy early wins**, so teams that stop at the checklist end up midfield. Plus a **red herring**.

### 5.1 Blockade law ⭐ (core, alien)

**Rule:** certain hidden pairs of qubits ("blockade pairs") have a **giant conditional frequency shift**: when one is in \|1⟩, the other's transition frequency jumps by χ (tens of MHz, much larger than any Rabi rate). A pulse at the qubit's normal frequency then simply **misses**: the excitation doesn't happen.

**Hamiltonian:** `H_block = Σ_{(i,j) ∈ B} χ_ij · n_i n_j`, with χ_ij/2π ≫ Ω/2π (Rabi rate).

**Hidden parameters:** the blockade pair map B (not the same as the CZ coupling map), the shifts χ_ij.

**Built (M3, 2026-12-08):** config key `blockade: [[i, j, chi_ghz], ...]`, same diagonal mechanism as the static ZZ. Dev device: χ/2π = 50 MHz on (2,3) and (3,4). **Design rule:** no *conditional collision* at flux 0, i.e. no exchange transition of a CZ pair (e.g. |11⟩↔|20⟩) brought within `exchange_cut`·J of resonance when a blockade partner is excited (danger zone χ ≈ −(Δ+α)). That would be real leakage at idle and makes the simulator ~10× slower. A test checks the device file. Physics notes §14.

**Discovery path:**
1. Calibrate π-pulses on qubits a and b separately: both work.
2. Excite a, then b: b's excitation fails (its IQ cloud stays at \|0⟩).
3. Spectroscopy on b *with a excited*: the line has moved by χ. Then map the pairs efficiently.

**Exploit:** driving b at `f_b + χ` excites b **only if a is in \|1⟩**: a native conditional gate. Teams who understand the law get a powerful tool.

**Impact on tasks:** the textbook GHZ circuit fails, because pulses at the nominal frequency miss whenever a blockade neighbour is excited.

**Physics hook / reveal:** this is the **Rydberg blockade** of neutral-atom computers, realised here as an extreme conditional (ZZ-type) shift. The "alien" chip borrows physics from another platform.

### 5.2 Memory law (advanced, alien)

**Rule:** the chip **remembers its drive history within a shot**. A hidden mode (an unmeasurable two-level system) absorbs a little energy from every drive pulse on its host qubit(s) and, once excited, **shifts the host qubit's frequency**. So the 1st, 2nd and 3rd identical pulse don't do the same thing. Everything resets at the start of each shot.

**Model:** hidden TLS `g` driven weakly by the host's pulses (∝ amplitude × duration), dispersive coupling `χ_g · n_host · n_g`, own T1.

**Decided (2026-12-08, M4):**

- **Incoherent pump.** Every pulse on the host, whatever its frequency or phase, excites `g` with probability ε = 1 − exp(−κ·|A|·T) (A = amplitude, T = duration in ns), applied when the pulse ends. `g` never holds a superposition and is never entangled with the host. So after k pulses p_k = 1 − (1 − ε)^k, fading with T1_g. Exact and cheap: ρ = two branches (g = 0, g = 1) of 243×243, each evolving with its own host frequency, with weight moving from branch 0 to branch 1 at each pulse and back by decay (the spec's "×2").
- **Not chosen:** a coherent rotation of `g` by each pulse. It gives revivals and entanglement with the host, is ~4× slower and looks less like "absorbing energy".
- **One host.** Dev device: q4, χ_g = 6 MHz, κ such that a π-pulse (A ≈ 0.45, 40 ns) gives ε ≈ 0.25 (κ = 0.016 per a.u.·ns), T1_g = 3 µs. A 6 MHz shift first looks like miscalibration (a 40 ns π-pulse loses a few %); a Ramsey after a few pulses shows it plainly.

**Hidden parameters:** which qubit hosts the mode, χ_g, absorption κ, the mode's T1.

**Discovery path:** repeating the same pulse n times doesn't give n times the rotation. Comparing sequences with 1, 2, 3, 4 pulses, and with idle gaps between them (the memory fades with the mode's T1), shows the pattern.

**Impact on tasks:** circuits that reuse pulses on the host drift off-resonance. Teams that understand it re-tune later pulses, or wait for the memory to fade.

**Physics hook:** non-Markovian dynamics from a hidden environmental mode, an active research topic in superconducting qubits (TLS defects coupled to qubits).

### 5.3 Mirror law (reserve, not in the current plan)

Every pulse on qubit i also applies a weak copy (e.g. 10 %) to a hidden "twin" qubit, **not** a neighbour. Physical version: strong control-line crosstalk to a distant qubit. It can be cancelled by an inverse correction on the twin.

### 5.4 Realistic anomalies (the checklist's easy wins)

Pick **1–2**. **Decided 2026-12-08 (M5): three**: leakage, TLS defect and readout decay (Davide chose "both" on top of the wanted leakage). The sick qubit is not built: quasi-static 1/f noise needs an average over ~7 detunings, ~7× slower on that qubit.

| Anomaly | Signature | Mechanism |
|---|---|---|
| **TLS defect** | T1 drops sharply at one flux/frequency | Qubit resonant with a defect |
| **Leakage to \|2⟩** (wanted, Davide 2026-12-08) | Fast pulses lose population; a faint **third IQ cloud** | Strong drive on one qubit: leakage needs π-pulses ≲ 8 ns, i.e. drive strength K ≳ 0.12 GHz/a.u. (with \|A\| ≤ 1), and/or a smaller \|α\|. Physics notes §5.3 |
| **Readout decay** | IQ **streaks** from \|1⟩ to \|0⟩; P(0\|1) ≫ P(1\|0) | \|1⟩ decays during readout |
| **"Sick" qubit** | One qubit with much shorter T2, Gaussian Ramsey decay | 1/f flux noise on that qubit |

### 5.4b Qubit–qubit exchange J (realistic physics, decided 2026-12-08, built with M3)
Coupled pairs (the CZ layout) get an exchange coupling J (b_a†b_b + h.c.), modelled where it matters:
- **near resonance** (|Δ_ab| < Δ_cut, a few J): exact exchange on that pair during free evolution, so tuning two coupled qubits together gives real **swaps** and **avoided crossings** (gap 2J) in spectroscopy;
- **far from resonance**: only its dispersive remainder, the static ZZ, computed from J (physics notes §7.1, eq. ζ).
Consistency: T_nom = π/(√2 J), so T_nom = 200 ns ↔ J/2π ≈ 1.8 MHz.

**Built (M3, 2026-12-08):** config keys `exchange: [[i, j, j_ghz], ...]` (subset of `cz_pairs`) and `exchange_cut` (default 20). Dev device: J/2π = 1.77 MHz on the 4 CZ pairs. Each *transition* (|x_a,x_b⟩↔|x_a+1,x_b−1⟩) is near if |ΔE| < cut·J (35 MHz), checked for every state of the blockade spectators in 0/1. Near: exact, also during pulses (the near pair joins the pulse block). Far: diagonalised exactly per pair, giving frequency shifts, ZZ and |2⟩ shifts. The engine's basis is the dressed one, and drives are dressed too (weak crosstalk through J). Neglected: effects through two couplings (~J²/Δ ≈ 0.1 MHz, only at next-nearest-neighbour collisions). Checked against a brute-force Lindblad simulation with full J: < 1e-3 (2 qubits), < 4e-3 (3-qubit chain with blockade). Physics notes §7.1.1.

### 5.5 Red herring
At least one qubit is **clean**: no laws, no anomalies. Teams that "find" anomalies everywhere lose discovery points.

**Built (M5, dev device):** one qubit per effect, q0 clean (guarded by a test).

| qubit | effect | hidden parameters |
|---|---|---|
| q0 | red herring: clean | — |
| q1 | **TLS defect** at 5.280 GHz, between q1 and q4: a swap 4–1 tunes q1 across it | Lorentzian extra relaxation, FWHM 2 MHz, T1 0.5 µs at the peak; each transition (0→1, 1→2) at its own frequency |
| q2 | **leakage**: drive K = 0.18 GHz/a.u. (others ~0.05): π-pulses down to 5 ns, P2 ≈ 0.01 at 8 ns, 0.09 at 6 ns, 0.16 at 5.2 ns; DRAG β = −1/(2πα) removes it | `drive_ghz_per_au` |
| q3 | **readout decay**: \|1⟩ lives 4 µs during an 800 ns readout window: streaks towards \|0⟩, P(0\|1) = 10.5 % vs P(1\|0) = 1.4 % | `readout.decay_us`, `readout.window_ns` |
| q4 | memory law (§5.2) | |

**Challenge device (M7, 2026-12-08, `device_configs/challenge_device.yaml`):** every role moved off the dev device, so nothing learnt on a demo carries over. Layout a "T": hub q0 with q2, q1, q4, and q3 on q4. Blockade on two disjoint pairs, (0,3) 65 MHz and (2,4) 45 MHz. Memory on q2 (χ_g 8 MHz, ε ≈ 0.20 per π-pulse, T1_g 4 µs). Readout decay on q0 (3.5 µs), TLS on q3 at 5.142 GHz (between q3 and its partner q4), leakage on q4 (strong drive, α −0.195). q1 clean. Textbook GHZ 0.22, so F_base = 0.5.

**Redesigned 2026-12-10, after the first blind AI test (§9; decided by Davide: "subtler laws" and "a second goal"
together):** memory moved to **q1** (a leaf with one CZ partner and no blockade partner, so every GHZ pulses it twice
with a CZ between; κ 0.013 → 0.03: ε ≈ 0.24 per 40 ns π/2), **q2 clean**, the blockade on **one pair (0,3) at
20 MHz** (was 65 MHz; the (2,4) pair removed, because two blockade pairs plus a memory host would leave no clean
qubit). A 40 ns π-pulse with the partner excited now hits 26 % instead of missing, and the native conditional gate
needs a selective (≳ 80 ns) pulse. Textbook GHZ 0.275 (F_base 0.5), textbook W 0.796. Rejected along the way: two
blockade pairs sharing q3 with q4 clean (the leakage would have to move, more collision risk).

### 5.6 Design rules
- **Layering:** some laws only become visible after another is understood (e.g. the memory law looks like plain miscalibration until pulses are well calibrated).
- **Conditional visibility:** some effects only appear in a regime (a frequency, a pulse speed, a neighbour's state).
- **Consistency:** the simulator uses the same model for every request: no shortcuts that could be detected and exploited.
- **Device files (M7, checked by `tests/physics/test_devices.py` on every device):** no exchange transition near resonance at flux 0 for any blockade spectator state; qubits sharing a neighbour ≥ 80 MHz apart and their |11⟩↔|20⟩-type transitions ≥ 20 MHz off; readout clouds ≥ 2.5 σ apart; public frequencies 5–40 MHz off; every law and anomaly present, one clean qubit; blockade pairs are not CZ pairs; the blockade misses and hits on the device itself.

### 5.7 Decoherence
Every qubit has T1/T2. All qubits decay while any operation runs, so long circuits lose fidelity **and** cost more (§7).

---

## 6. Challenge structure

### Phase 1: Explore
Teams query the device to understand it. Not scored directly, but every query adds to Q.

### Phase 2: Target tasks
- **Task 1 (agreed): `ghz5`**, prepare (\|00000⟩ + \|11111⟩)/√2 with the highest fidelity.
- **Task 2 (decided 2026-12-10, after the blind test): `w5`**, the 5-qubit W state, 150 points (250 until §7.3b was applied), any local phases
  accepted (as GHZ: the frames are hidden). Textbook circuit: split steps along a spanning tree, 3 CZs per edge,
  F = 0.796 on the challenge chip. It rewards driving the chip like a real lab more than the alien laws: W lives in
  the single-excitation states, where the blockade term n0·n3 vanishes. The strong solution hops the excitation from
  the hub by flux through the exchange J (~100 ns per split, no pulse on the memory host) and reaches q3 with two
  selective blockade pulses: F ≈ 0.985 with the true parameters, F' 0.87–0.90 in the reference notebook. So `ghz5` tests
  the laws, `w5` tests the lab skills, and the leaderboard keeps moving after GHZ.
- Earlier candidates (2026-12-09):
  | Idea | Rewards | Risk |
  |---|---|---|
  | ~~⭐ Bell state on a named pair with no CZ~~ (Davide's pick; **dropped in effect by the blind test of 10 Dec**: the AI built this CNOT from the blockade for `ghz5` anyway, §9) | the blockade: a pulse at f_i + χ is a native conditional gate, short and clean, against a textbook SWAP chain (long, worse) | naming the pair hints it is special (weak: why it can entangle is still to discover) |
  | GHZ in limited total time | short pulses (leakage, DRAG), the blockade as a faster gate | another GHZ, little new |
  | A state after N pulses on every qubit (e.g. 10 Rabi cycles, end in \|1⟩) | the memory: the host drifts unless compensated | strong hint that drive history matters |
  | "Find the hidden state" (we prepare it, teams read it) | readout skill, the readout decay | uses no alien law |
  Older idea: "use the blockade to prepare an equal superposition of all states allowed under blockade".
- Teams submit a sequence; the server computes the fidelity on the true model and returns **only the score F'** (§7),
  **with 3 decimals** wherever a team sees it (decided 2026-12-09: no noise-free number to tune a circuit against;
  the platform rounds it once, where it gets it from the scorer).
- **Unlimited attempts**, each costs query units.

### Phase 3: Optimise
Teams keep improving their best submission. Decoherence already lowers the fidelity of long circuits, so short, smart circuits score higher automatically. **Tie-break:** lower query cost Q.

### Discovery report
During the event, teams submit a **structured discovery report** (`POST /submissions/discovery`, latest one counts):
- **claims** about the laws: blockade pairs, memory host, layout, anomalies found;
- **estimates** of parameters **with error bars** (e.g. χ, T1s). Overconfident wrong estimates are penalised more than honest ones.

It's graded **automatically** and stays **hidden until the final reveal**. No live Q&A.

**Public format** (handout §5; Davide's OK and his key, 2026-12-10, N5), deliberately generic so that it names no law:
- `estimates` with standard names: `q<k>.freq_ghz`, `q<k>.t1_us`, `q<k>.t2_us`, the calibration parameter names.
- `claims.coupled_pairs`: the pairs where CZ entangles.
- `claims.effects`: a list of `{qubits, type, condition, description, parameters, evidence}`, with `type` one of
  `crosstalk`, `dephasing`, `extra_decay`, `frequency_shift`, `leakage`, `readout`, `other`.
- No list of "ordinary" qubits: it would tell teams that a clean qubit exists. The red herring is graded through
  false positives instead.
- How a claim is matched, public in the handout §5 since 2026-12-10 (after the third blind test): its `type` fits
  the effect and its qubits overlap by at least half (Jaccard), the closer the more it earns; one claim per effect;
  parameters compared by kind of unit and the most name words in common, never with none in common (the third
  blind test had a correct period compared with a decay time), scored like estimates; the free text read by the
  organisers. The fidelity of a task: the exact density matrix, every noise averaged in (handout §2.6).

Grader mapping (secret):
- blockade pair {a, b} ↔ a `frequency_shift` effect on {a, b} (χ ↔ its shift parameter);
- memory host h ↔ an effect on [h] whose condition is the drive history (χ_g and the mode's T1 ↔ its parameters);
- TLS defect ↔ `extra_decay`; leakage ↔ `leakage`; readout decay ↔ `readout`; sick qubit ↔ `dephasing`;
  mirror (reserve) ↔ `crosstalk`;
- any effect claimed on the clean qubit is a false positive;
- estimates: a bounded score that rewards honest error bars (e.g. a capped Gaussian log score).

### Live leaderboard
Public, real time: each team's `live_score`, best F' per task, and Q. The law bonus is **not** shown live.

---

## 7. Scoring

```
live_score  = task_points × efficiency        (shown live on the leaderboard)
final_score = live_score + law_bonus          (law_bonus revealed only at the end)
```

### 7.1 Task points
```
task_points = Σ_t  P_t × F'_t
F'_t        = max(0, (F_t − F_base,t) / (1 − F_base,t))
```
- `P_t`: value of task t: **ghz5 = 350, w5 = 150** (decided 2026-12-10, §7.3b; total 500, so the law bonus stays 35 % of 500 = 175).
- `F_t`: the team's **best** fidelity for task t.
- `F_base,t` (hidden) = **max(fidelity of the obvious textbook circuit that ignores the hidden laws, fidelity of the empty circuit)**. At or below it scores 0, so lucky guesses earn nothing, and doing nothing never earns points (the empty circuit already has F = 0.5 on GHZ, and the textbook circuit may do worse than that because of the laws). Decided 2026-12-08.
- **The textbook circuit (decided 2026-12-08, M6):** what a team that ignores the laws but measures everything textbook perfectly would write: dressed frequencies at flux 0, exact π/2 amplitudes of 40 ns pulses, the coupled pairs, nominal CZ; GHZ = Y/2 on all, then CZ + (−Y/2) along a breadth-first tree. Code: `simulator.textbook_circuit`; its fidelity goes into the YAML and a test keeps it in sync. Dev chip: 0.209 (0.889 without the laws), so F_base = 0.5 there.
- **Calibration reports give measured values (decided 2026-12-08, M6):** what a careful measurement at flux 0 finds (T1 including a TLS tail, Ramsey T2, the dressed frequency), so a report never contradicts the team's own data. Frequencies get ±0.5 MHz noise, times ±5 %.
- **GHZ fidelity accepts any relative phase:** F = max over φ of the fidelity with (|0…0⟩ + e^{iφ}|1…1⟩)/√2 = ½(ρ_aa + ρ_bb) + |ρ_ab|. The frame the phase refers to (each qubit's zero-flux frequency) is hidden, so the score measures entanglement quality, not a guessed frame. Decided 2026-12-08.

### 7.2 Efficiency: the query penalty (heavily weighted)
```
efficiency = 1 / (1 + Q / Q0)
Q          = Σ query costs (experiments + calibration reports + submissions)

experiment cost = shot_factor × (1 + T/T0) × (1 + 0.25 × (measured qubits − 1))
shot_factor     = max(shots / 500, 0.2)
T               = T_active + 0.02 × T_idle
```
- `T_active`: duration of pulses + CZs; `T_idle`: duration of idles. `T0` = 1000 ns (kept after the blind tests, 2026-12-10). Long experiments are expensive.
- **Idle time is priced at 1/50 of active time** (decided 2026-12-08, open question 8). With full-price idles a T1 curve (20 delays of 5–100 µs, 500 shots) cost ≈ 1070 ≈ 3.6 × Q0, which priced coherence measurements and the memory law (it fades over idle gaps) out of reach and pushed everyone to the calibration report. With the weight it costs ≈ 40 (≈ 0.14 × Q0): still a real cost, no longer a wall.
- Shots and measured qubits are priced in, because one IQ query with many shots and many qubits carries a lot of information.
- Calibration report = 3, task submission = 5 (kept after the blind tests, 2026-12-10). A score is very informative, so submissions are never free.
- `Q0` = **600** (decided 2026-12-10, §7.3b; was 300): spending Q0 halves the score.
- **Multiplicative, not subtracted:** doing nothing never beats exploring; every query shrinks all achievements.
- A high **safety cap** per team protects the server (not a strategic budget), plus rate limiting.

### 7.3 Law bonus (revealed at the end)
- Graded automatically from the discovery report: blockade pairs, memory host + behaviour, layout, anomalies (red-herring false positives subtract), parameter estimates (error-bar aware).
- Worth up to **35 %** of the maximum task points: **175 of 500** with `ghz5` and `w5` (decided 2026-12-09, was 20 %).
  Its split (agreed 2026-12-10, with the key, N5): estimates 0.3, coupled pairs 0.2, effects 0.5 (`grading.py`; the
  key is `grader_key.yaml`). Finding a law costs queries (the blockade hunt ≈ 40–150 Q: 6–20 % of the live score
  at Q0 = 600, counted from Q = 0), so its bonus must clearly pay that back: discovery must be the winning
  strategy, not a luxury.
- **The handout says it openly**: a hidden bonus, graded at the end, can change the ranking. A surprise, not an ambush.
- **Not** multiplied by efficiency (the discovery was already paid for in queries).
- **Teams are told the exchange rate, not the answers (decided 2026-12-10, after the third blind test).** The AI
  reached a good F', then stopped exploring: each discovery experiment visibly lowered its live score, while what a
  law earns was unknown until Sunday (it missed the TLS and the readout decay, worth ~13 points each, against ~11
  points of live score for 30 more Q). So the handout (§4.3, §5) and the briefing (slides 10, 11) say: effects are
  half the bonus (87.5 points); a hidden effect found and characterised is worth roughly 7–20 points (the key's
  weights: 1–3 of 13 effect points); textbook facts score nothing as effects; and a worked example of what 30 Q
  costs. No law, qubit or count of effects is revealed. Rejected with it: a cheaper query cost once F' is high
  (cheap task attempts make F' an oracle to tune circuits by; cheap experiments give the leaders cheap discovery),
  and a "laws found: k" counter (each report would test a guess). See §10.

**The leaderboard is one input, not the verdict** (2026-12-09): the winners are chosen also on the Sunday pitch and
the jury's judgement; the final score is one of the parameters.

**Calibrating the constants** (2026-12-09): the reference notebooks measure, per task, the best law-aware F and the
Q a careful campaign spends; then P_t, Q0 (target: a careful team ends at efficiency ≈ 0.5) and the costs are set,
and checked in the blind AI test.

**After the redesign (2026-12-10, `notebooks/reference_solution.ipynb`, both tasks):** the same kind of campaign
on the new chip finds everything (frequencies, CZ pairs, the 20 MHz blockade to 0.5 MHz, the memory on q1 and its
7.9 MHz period, the hub's flux curve and J to every neighbour) and scores **`ghz5` F' 0.81–0.83, `w5` F' 0.87–0.90 at Q = 268** (two runs: shot noise)
(efficiency 0.53, live score 222–228 of 500). The GHZ uses the host's window matched to the memory period (measured with
a cheap Ramsey-like scan, not with submissions); the W hops by flux. A third trap found: a single 60 ns Ramsey can
miss the memory host when the shift turns its phase by nearly a whole turn, so the search uses two waits.
**Q0 = 300 stays** until the second blind test.

**First numbers (2026-12-09, reference notebook 1, before the redesign):** a scripted campaign with
hindsight, through the public API only, finds every frequency (to ~0.05 MHz), the CZ pairs, both blockade pairs
(shifts within 1 MHz) and the memory host, then submits a GHZ that uses the blockade as a native CNOT and pulses the
host once, last: **F' ≈ 0.92 at Q = 190** (0.919 and 0.924 in two runs: shot noise) (efficiency 0.61 at Q0 = 300, live score 141 of 250). The best circuit
built from the true parameters gives F' ≈ 0.92, the textbook one 0 (F = 0.22). Q by step: spectroscopy 49 + 16,
Rabi 27, Ramsey 34, coupling map 5, blockade search 9 + shifts 35, memory 9, one attempt 5. Real teams, without
hindsight, will spend 2–3× more: **Q0 = 300 stays** (a good team near efficiency 0.4–0.5). Two traps found on the
way, both fair: fast resonant pumping makes the leaky qubit look like a memory (|2⟩ read as |1⟩), and resonant
pumping hides the real memory (the host's own pump pulses miss once its line moved); an off-resonant pump
separates them.

### 7.3b After the second blind test: reward understanding (decided 2026-12-10, applied: ghz5 350 / w5 150, Q0 600)

**The problem.** With Q0 = 300 understanding the chip loses points: the reference solution (everything understood,
Q 268) scores 225, the blind AI (memory not understood, stopped at Q 132) 255. A team at Q 132 that spends ~120 Q
to understand the memory and lifts `ghz5` from 0.556 to 0.82 ends **8 % below** where it was. The AI stopped for
exactly that reason, and real teams with AI assistants will do the same.

**Proposal (only numbers change, not the chip or the formula):** `ghz5` 350 points, `w5` 150 (total still 500, so
the law bonus stays 35 % of 500), **Q0 300 → 600**. Effect on the same scenarios, relative to the AI stopping:

| Option | learn memory, +60 Q | learn memory, +120 Q | reference |
|---|---|---|---|
| now (Q0 300, 250/250) | +4 % | −8 % | −12 % |
| Q0 600 | +9 % | +1 % | −2 % |
| ghz5 350 / w5 150 | +12 % | 0 % | −4 % |
| **ghz5 350 / w5 150 + Q0 600** | **+18 %** | **+10 %** | **+7 %** |
| F'² + Q0 600 | +22 % | +13 % | +8 % |
| all three | +43 % | +33 % | +28 % |

With Q0 600 a 5-Q attempt must still add ~0.01 to F' to pay off, so Q keeps mattering. F'² (the last bit of
fidelity worth most) is the stronger lever, kept in reserve: harder for teams to reason about.
**To apply:** task points in `challenge_device.yaml` (Davide), Q0 in the platform config (Filippo), the handout's
numbers, §7.1/§7.2 here, then rerun `test_m6` / the platform tests.

### 7.4 Example (illustrative; written for task points max 700, Q0 = 300)
| Team | Style | Task points | Q | Efficiency | live_score |
|---|---|---|---|---|---|
| A | careful, smart experiments | 630 | 200 | 0.60 | **378** |
| C | rushes, guesses | 350 | 60 | 0.83 | 292 |
| B | AI brute force, perfect fidelity | 700 | 800 | 0.27 | 191 |

Understanding beats both guessing and brute force.

---

## 8. Platform and backend

### 8.0 QCentroid
The event runs on **QCentroid** (accounts, possibly hosting). How the device integrates is still unknown, so we build **hosting-agnostic**: one Docker image + env vars, SQLite or Postgres. If QCentroid can't host it, we rent our own server.

> ⚠️ **CRITICAL OPEN QUESTION: interactive querying vs. batch jobs**
>
> Can participants query our device **interactively** (query → think → next query), or does QCentroid only run submitted solver code as **batch jobs**? In a batch job, a team's script could run a whole adaptive experiment loop on its own, which is exactly the "let the AI automate everything" behaviour. If batch jobs are the only option, we must at least **count every device query inside a job**, so the query score still works.

**QCentroid's answer (2026-12-09, evening) [TBD]:** each team gets a container on a "Nexus" server, used like a
remote computer where the team runs its own code (hence their idea of Cython). The device stays outside those
containers, on our server, and the teams' code calls its API: compatible if the containers can reach our server
(internet, or one container of ours on their internal network that no team can open). Our code inside a team's
container is rejected: Cython hides the code's text, not the secret values, and nothing would count the queries.
Staying on QCentroid only (Filippo, same evening), in order of preference [TBD: their answer]: one container of ours
for all teams (no change); our container next to each team's, sharing only localhost (small changes, no live
leaderboard across teams); our server inside each team's container as a user of its own (only if the team is not
root; `/proc` must hide our processes, else their CPU and memory give the coupled pairs away). Details:
`FILIPPO_NOTES.md` §1. Their platform (research, 9 Dec night): the teams' servers are LaunchPad, a JupyterHub on
Kubernetes; "Nexus" is their registry of images and packages. The simplest fit: one container of ours in their
cluster, with one network route from the teams' servers, no code change [TBD: for now the original plan; we decide
on 10 Dec].

Other questions for QCentroid (hosting, deploy, teams, who to call on event day): the living list is in
[`FILIPPO_NOTES.md`](FILIPPO_NOTES.md) §1, kept by Filippo.

Decision rule: yes to all → QCentroid primary, cloud backup. Any "no" → cloud (or our own server) primary. Always: a laptop + tunnel as the last resort.

### 8.1 Simulator (from scratch)
- Python + NumPy at runtime (no Qiskit/QuTiP in the hot path).
- 5 transmons, 3 levels each (243-dim), + the hidden memory mode (×2) → density matrix of 486×486. Evolution: unitary step + per-qubit decay channels, cached propagators. **Target p95 < 1 s per query.**
- One config file holds all hidden parameters (`device_configs/challenge_device.yaml`).

### 8.2 Validation (dev only)
- With all laws/noise off, our simulator must match **QuTiP** on small cases.
- One **signature test per law/anomaly** proving it shows up in the data as described in §5.
- Physical sanity: trace(ρ) = 1, ρ Hermitian and positive.

### 8.3 Server / API (implemented, see `PLAN.md`)
FastAPI; one API key per team; atomic query-cost accounting; full query log; per-query deterministic seed (any result can be recomputed exactly); live leaderboard; admin endpoints.

### 8.4 Security / anti-leak
- Error messages never reveal internals; crashes return "internal error" and aren't charged.
- **Validation is structural only.** Invalid experiments are free, so a check using hidden physics (e.g. rejecting CZ on uncoupled pairs) would be a free oracle. That's why CZ is accepted on any pair.
- Always return sampled shots, never exact values.
- Calibration parameter names never hint at hidden laws (only standard quantities like `q2.t1_us`).
- Crashes must not depend on hidden physics. Test extreme inputs.
- Response time depends only on what the team sends, never on hidden physics. **Decided 2026-12-08:** the
  simulation time does depend on hidden physics (blockade χ chunks the dissipation, the memory doubles the work after
  the first host pulse, pulse blocks grow with the hidden exchange partners), so the **platform pads every response**
  to a time computed only from public quantities of the request (number of operations, total duration, shots),
  rounded up to fixed steps. Making the engine uniformly slow was rejected (every query at the worst-case price).
- **Bounded work per request (decided 2026-12-08):** (c) a per-simulation time limit on the platform (a request
  that hits it fails with a generic error, not charged; its cause must not depend on hidden physics beyond what the
  padding already hides), and (b) a cap on the total sequence duration, `MAX_CIRCUIT_DURATION_NS` = 200 µs in
  `contracts/` (CZ at its nominal length; CZ durations ≤ 1 µs). Plus faster long idles in the engine (M6).
- Rate limiting, a strong admin key (admin is off without one), HTTPS.
- **Physics fixes after the security pass (decided 9 Dec):** (1) a calibration report quotes its uncertainty from the *reported* value (5 % of it; frequencies a fixed ±0.5 MHz), never from the true one; (2) the engine's work never depends on where a qubit sits relative to its TLS (chunk sizes from T1/T2 only), so no narrow flux zone is slower than the platform's measured bounds; (3) the challenge device's seed has 128 random bits; (4) `contracts/`: every number in an operation must be finite and a pulse lasts ≥ 0.5 ns (`MIN_PULSE_NS`), proposed by Filippo, agreed by Davide. Tests guard each one.

### 8.5 Participant starter kit
- Handout with the public spec (§2–3, §7 formulas without hidden values) and the API.
- Tiny Python client. **No offline simulator.**
- Example notebook running a trivial experiment **against the real server**.

---

## 9. Testing before the event

**Blind AI test:** a fresh project, in an environment that **cannot see this repo** (e.g. a cloud session or another computer), gets only the server URL, one API key and the handout. We let the AI work alone, without helping, and see how far it gets. Then we read its query log.
- Solves everything → strengthen the hidden laws, retune Q0.
- Stuck at the start → the handout or the first steps are too hard.
- Also: look for **loopholes**.

Later: a second test with a person + AI, closer to real teams (to do: Filippo, 2026-12-10).

**First blind test, 10 Dec (Davide's PC):**
- The setup: Claude Code in a container that saw only the handout; the image built from `main` (b3dc5c3); `PADDING=0`.
- **The result: it solved the chip in ~26 minutes**, with 434 queries.
  - Score: F' 0.949 at Q 135.9 (efficiency 0.69), a live score of 163. Our reference notebook got F' 0.92 at
    Q 190 (~140), with hindsight.
- Found:
  - every frequency, to 10 kHz;
  - the CZ graph;
  - **the blockade, fully**: both pairs, 65.0 and 45.0 MHz, both directions. It used it as a native 40 ns CNOT;
  - q0's readout decay;
  - the red herring: it reported nothing on q1;
  - T1 roughly.
- Half-found:
  - **the memory**: "q2 loses ~20 % of its coherence early", on the right qubit but as a symptom only, with no
    mechanism. It still avoided it: q2 joined last, with one pulse. This is our plan B;
  - q4's leakage: "maybe a |2⟩ cloud".
- Missed: the TLS.
- Unclear in the handout, by its account:
  - the sign of `phase_rad` against the detuning;
  - whether `coupled_pairs` means the CZ pairs only;
  - whether estimate names outside the list are graded;
  - F_base: hidden on purpose;
  - the event hours: empty only on a local server.
- Why it was quick:
  - A 65 MHz shift is huge: one screen of 10 pairs × "π on one, π on the other" (20 queries) shows it.
  - It also looks like textbook physics, a giant ZZ: the AI named it "dispersive shift" at once.
  - The textbook GHZ fails loudly and points straight at it.
  - `ghz5` doesn't need the memory understood, only its host pulsed last.
- **Decided (Davide, 10 Dec): (A) and (B) together**, i.e. the redesign in §5.5 and the task `w5` (§6). The options were:
  - (A) keep the chip; the law bonus rewards mechanisms (the memory's cause, its decay, the TLS, the leakage), and
    a second task that needs the memory understood;
  - (B) make the laws subtler in `challenge_device.yaml` (a smaller blockade shift, a memory that `ghz5` can't
    dodge), then rerun the reference notebook and a second blind test;
  - (C) a new law (§5.3): too late to build and validate.

**Second blind test, 10 Dec (new chip, same setup):** live score 254.9, Q 132, ~15 min of queries (352
queries, all at the 100-shot floor). **`ghz5` F' 0.556** (F 0.78), **`w5` F' 0.912** (F 0.982).
- **The memory held.** It never found it. It saw it only as "CZ(0,1) leaves −0.27 rad on q1" (the memory's
  average phase, wrongly attributed) and couldn't explain why GHZ stopped at 0.78. That is the predicted
  "memory not understood" range (F' 0.47–0.80): `ghz5` now separates teams (the reference gets 0.81–0.83).
- **The blockade is still found** (20.0 MHz exactly, used as a conditional flip in both tasks), but it no
  longer gives the GHZ away on its own.
- **`w5` was solved fully, and better than our reference** (0.912 vs 0.87–0.90). It used flux this time (124
  `set_flux`): hops from the hub through J ≈ 1.8 MHz, plus the blockade for q3. The first, CZ-built W scored
  0.24 (1.9 µs). So `w5` rewards the lab skill as designed, and a strong team will max it.
- **Still missed:** TLS, leakage, readout decay (it noted q0's worse readout as cloud overlap, not decay).
  These are the law bonus's job, judged at the end.
- **Handout points it raised:** the sign of a measured conditional phase; the textbook baseline not defined (on
  purpose); whether (0,3) belongs in `coupled_pairs` (it chose right: no); no estimate names for drive strength
  or flux (effects, as designed); the server answered outside the event hours (local test, no window set).
- **Decided (Davide, 10 Dec): keep the chip as it is.** Next question: the scoring, so teams push for a better result instead of stopping early (open).

---

## 10. Decided against

- **Per-team device parameters:** one device for everyone.
- **Parity-only readout:** replaced by raw IQ readout (§3).
- **Abstract unlabeled gates (G1–G5):** replaced by a lab-like interface (pulses, flux, CZ, idle).
- **Fixed server-set shots / aggregate counts only:** teams choose shots and get per-shot IQ points; shots and qubits are priced into the query cost instead.
- **Memory law as an abstract "angle halving" rule:** replaced by a physical hidden mode (§5.2).
- **Cheaper queries once a team's F' is high** (2026-12-10): cheap task attempts would turn F' (3 decimals) into an oracle to tune circuits by trial and error; cheap experiments would give the leaders cheap discovery. Instead the teams are told what a discovery is worth (§7.3).
- **A "laws found: k" counter on the leaderboard** (2026-12-10): each new report would test a guess.
- **Rydberg blockade as an exact projector:** replaced by a giant conditional shift (§5.1), physically consistent on a transmon-like chip.
- **Hidden gate durations:** teams set pulse durations themselves.
- **Live Q&A / oral defense with judges:** understanding is checked by the auto-graded discovery report + query logs.
- **Limited submissions:** unlimited, each costs query units.
- **Mid-event recalibration / parameter switch.**
- **Sandbox device / local mock client:** the server is the only source of information.
- **Hint shop:** no hints. *Exception kept:* paid calibration reports of **standard** parameters only (they cost Q and reveal nothing about the hidden laws).
- **Fixed budget as the main constraint:** replaced by the query-cost term in the score (a high safety cap remains).
- **A realistic-only chip with textbook anomalies:** an AI checklist would solve it; hidden alien laws are needed.
- **Full exchange coupling J at all times** (non-diagonal 243-dim Hamiltonian): breaks the engine's exact block/local structure, several times slower, new validation; replaced by near-resonance exchange (§5.4b).
- **Splitting into two repos to keep the platform owner blind:** the blind test is an AI in a fresh environment instead.

## 11. Open questions

- [ ] **Interactive vs. batch jobs on QCentroid (critical, §8.0)** + the other QCentroid questions
- [x] Final parameters for the challenge device: `challenge_device.yaml` (M7, 8 Dec; redesigned 10 Dec after the first blind test, §9). Anomalies chosen 2026-12-08: leakage, TLS, readout decay
- [x] Task list beyond `ghz5`, their P_t, and F_base for each: `w5` (10 Dec); `ghz5` 350, `w5` 150 (§7.3b); F_base of each in the device file
- [x] Scoring constants (2026-12-10, after the blind tests): Q0 600 (§7.3b), T0 1000 ns and the costs (calibration report 3, task 5) kept; law bonus 35 % decided 2026-12-09 (175 of 500), its split 0.3 / 0.2 / 0.5 agreed 2026-12-10
- [x] Discovery report format: the handout §5 + the grader mapping in §6, Davide's OK and his key (`grader_key.yaml`, 2026-12-10, N5)
- [ ] Server provider and size (if not QCentroid)
- [x] Event: **24 h non-stop, coding Sat 12 Dec 12:00 → Sun 13 Dec 12:00 2026 (Italian time; Sun 12:00–14:00 solution presentations, 14:00 semifinalists)**; MSc to PhD students; max 15 teams in total and max 5 per challenge (realistically ~4 on ours), 4 people per team; the other two challenges are by Accenture and IQM
