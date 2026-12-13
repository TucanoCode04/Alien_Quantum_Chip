# Playground tour: learning the chip's physics by trying things

SECRET (it names the hidden laws and the challenge device's answers). For Davide; never for participants.

Two playgrounds (start them with `.venv\Scripts\python tools\playground\server.py <device.yaml> --port <p>`):

- **DEV** = http://127.0.0.1:8765/ (`physics_dev_device.yaml`)
- **CH** = http://127.0.0.1:8766/ (`challenge_device.yaml`)

The left panel holds the hidden parameters. Edit them freely: nothing is saved to disk ("Export" shows the YAML).
Reload the page to go back to the file's values. Each step says **where**, **what to do**, **what you should
see** and **what it teaches**, with the notes section to read tomorrow ("Notes §N" = `docs/physics_notes.pdf`).

Cheat sheet of the two devices:

| | DEV | CH |
|---|---|---|
| layout (CZ pairs) | chain 0–2–4–1–3 | T: hub q0 with q2, q1, q4; q3 on q4 |
| f01 at flux 0 (GHz) | 5.118, 5.331, 4.967, 5.587, 5.236 | 5.458, 5.172, 5.061, 5.310, 4.930 |
| blockade | (2,3) and (3,4), 50 MHz | (0,3) 20 MHz (since 10 Dec; was (0,3) 65 and (2,4) 45) |
| memory | host q4, χ_g 6 MHz, ε ≈ 0.25, T1_g 3 µs | host q1, χ_g 8 MHz, ε ≈ 0.24 per π/2, T1_g 4 µs (since 10 Dec) |
| TLS defect | q1 at 5.280 GHz | q3 at 5.142 GHz |
| leakage (strong drive) | q2 | q4 (also small \|α\|) |
| readout decay | q3 (4 µs) | q0 (3.5 µs) |
| clean (red herring) | q0 | q2 (since 10 Dec) |
| exchange J | 1.77 MHz on every CZ pair | same |
| tasks | `ghz5` | `ghz5`, `w5` (since 10 Dec) |

---

## Part 1: one qubit (DEV q0, the clean one)

**1.1 The transmon itself.** Tab *The qubit (transmon)*, qubit 0, flux 0.
See the cosine potential, the first levels and their wavefunctions, E_J/E_C (~50+, the transmon regime).
Move flux to 0.3: E_J shrinks, levels come closer, f01 drops. Teaches: where f01 and α come from; why the
simulator only needs those two numbers. *Notes §2–3.*

**1.2 Tuning curves.** Tab *Chip map*. Look at "Tuning curves f(φ)": each qubit has a maximum at flux 0 and goes
down symmetrically; the bottom depends on `asym`. Change q0's `asym` on the left (0.42 → 0.1): the tuning range
gets much bigger. Teaches: flux only lowers frequencies; the asymmetric SQUID. *Notes §3.*

**1.3 One π-pulse, in detail.** Tab *Drive pulse lab*, qubit 0, press the defaults button, then Run.
- Envelope: a Gaussian, lifted so it starts and ends at 0.
- Spectrum: a peak at the drive frequency, with width ~1/T; the qubit's 0→1 and 1→2 lines are marked.
- Bloch trajectory: from the north pole to the south pole along a meridian.
- Populations: P1 ends ≈ 1.

Then:
- halve the amplitude: you get a π/2 (equator);
- set phase = π/2: the rotation axis turns (y instead of x);
- detune the frequency by 5 MHz: the trajectory no longer reaches the pole (a detuned Rabi);
- set duration 400 ns with the amplitude scaled down ×10: same rotation, a much narrower spectrum.

Teaches: the rotating frame, Rabi rate ∝ amplitude × K, phase = rotation axis, bandwidth ~1/T. *Notes §5.*

**1.4 Rabi.** Tab *Experiments*, "Rabi (amplitude)", qubit 0, isolate = yes. The first maximum is the π
amplitude (≈ 0.38 on DEV q0). The overlaid textbook curve matches. Then "Rabi (duration)": the same, in time.
Teaches: calibrating a π-pulse. *Notes §5.*

**1.5 Spectroscopy.** "Spectroscopy", qubit 0: a peak at f01 = 5.1183. Multiply the amplitude by 3: a second,
smaller peak appears at f01 + α/2 (the two-photon 0→2). Teaches: finding f01 and α from data, as teams must.
*Notes §5.3.*

**1.6 T1, Ramsey, echo.**
- "T1 decay", qubit 0: an exponential with T1 = 62 µs.
- "Ramsey", detuning 2 MHz: fringes at 2 MHz decaying with T2 (48 µs).
- "Hahn echo": decays with T2 too here (our dephasing is Markovian, so the echo does not help; on a real chip
  with 1/f noise it would).

Teaches: T1 vs T2, what pure dephasing is, why the echo exists. *Notes §8.*

**1.7 Readout.** Tab *Readout*, qubit 0. Three Gaussian IQ clouds for |0>, |1>, |2>, the assignment matrix
(nearest centre) and the separations in σ (≥ 2.5 everywhere: a design rule). Below: an illustration of where the
clouds come from (the resonator's response is shifted by the qubit's state; longer integration = smaller σ).
Teaches: why teams get IQ points, not bits; classification errors. *Notes §10.*

## Part 2: leakage and the anharmonicity (DEV q2, CH q4)

**2.1 Short pulses leak.** *Drive pulse lab*, DEV qubit 2, duration 6 ns, amplitude = π for 6 ns
(≈ 0.87; the page shows the 40 ns value, scale it by 40/6), Run: P|2> ≈ 0.09 at the end. The spectrum
of a 6 ns pulse is so broad it covers the 1→2 line (α = −221 MHz away). On CH q4 (α = −195 MHz, amplitude ≈ 0.92)
it is worse: P2 ≈ 0.16.

**2.2 DRAG fixes it.** Same pulse, DRAG β = −1/(2πα): 0.72 ns on DEV q2, 0.82 ns on CH q4. P2 drops below 0.004.
Look at the envelope plot: the Q quadrature is the derivative of the Gaussian. Then *Experiments*, "DRAG scan"
on the same qubit: P2 vs β has its minimum near that value.

**2.3 Readout sees it.** *Readout* on DEV q2: the |2> cloud is where leaked shots land: the "third cloud".

**2.4 Compare with the clean qubit.** Do 2.1 on DEV q0: the drive is weak (K = 0.061), so a 6 ns π-pulse needs
amplitude > 1: impossible. That is why only the strong-drive qubit can leak. Teaches: the leakage anomaly is a
*hardware* trait (strong line, small |α|), and how a team finds it. *Notes §5.3, §15.3.*

## Part 3: two qubits, the exchange J and the CZ

**3.1 The couplings table.** *Chip map*, "Couplings at this flux": per CZ pair, J, the dispersive shifts, the
static ZZ (tens of kHz), and for each transition (|10>↔|01>, |11>↔|20>, |11>↔|02>) its gap and whether it is
"near" (simulated exactly) or "far" (only its shifts). At flux 0 everything is far: a design rule.

**3.2 Tune into resonance.** In the flux field type flux 0.0899 for DEV q1 (`0,0.0899,0,0,0`): its line lands on q4's at 5.236 GHz in the level diagram. The pair (4,1) becomes "near" in the table.
Teaches: the near/far split. *Notes §7.1.1.*

**3.3 Swap.** *Experiments*, "Exchange swap", qubit 4, partner 1 (DEV). The excitation moves back and forth;
a full swap at π/(2J) ≈ 141 ns. Set detuning 3 MHz: faster, incomplete swaps (the generalized Rabi formula).
Do it with an uncoupled pair (DEV 0 and 3): nothing moves. On CH: pair 3–4 (or 0–1, the hub). Teaches: J is real,
only on CZ pairs, and how a team can map the layout. *Notes §7.1.*

**3.4 The CZ.** "CZ conditional phase", target 0, control 2 (DEV, a CZ pair): two Ramsey-like curves, control in
|0> and in |1>, separating as θ = π·T/200 ns. Repeat with target 0, control 3 (not coupled): the curves are
identical: a CZ on an uncoupled pair is just an idle. On CH try 1–2 (not coupled, but both on the hub). Teaches:
the layout is hidden, but every CZ attempt reveals it. *Notes §7.*

**3.5 Bell state.** *Circuit*, "Bell on first CZ pair", Run: joint states |00> and |11> with ~50 % each, GHZ
fidelity is for 5 qubits so ignore it here.

## Part 4: the blockade law (DEV (2,3), (3,4); CH (0,3))

**4.1 See it.** *Experiments*, "Blockade", DEV target 2, control 3, isolate = no. Two curves: control in |0>,
one line at f2; control in |1>, the line jumps to f2 + 50 MHz. A π-pulse at f2 with the control excited misses.
On CH: target 0 control 3 (+20 MHz): the two lines overlap at 40 ns, use a 100 ns pulse to see them apart.

**4.2 It is not a CZ pair.** Run "CZ conditional phase" on DEV 2–3: no conditional phase. The blockade acts on
pairs that are *not* coupled for the CZ. That is why the textbook checklist does not find it.

**4.3 Leaky for fast pulses.** Blockade sweep with pulse = 10 ns: the "missing" line is no longer clean: a 10 ns
π-pulse at the normal line still excites ~42 % (DEV) with the control in |1>; at 40 ns only ~0.5 % (50 MHz). On CH
(20 MHz) even a 40 ns π-pulse excites ~26 %; it takes ~80 ns to miss cleanly. Bandwidth ~1/T ≈ 100 MHz vs χ = 50 MHz.
Teaches: χ ≫ bandwidth is needed for a clean conditional gate; on CH that is the subtle part of the law.

**4.4 Use it.** *Circuit*: π on DEV q3, then π on q2 at f2 + 0.05 (edit the frequency in the JSON): q2 flips.
Without the first pulse, the same q2 pulse does nothing. That is a native CNOT-like gate (a Toffoli on q3, which
has two partners: try f3 + 0.10 with q2 and q4 both excited). Teaches: the exploit teams can find. *Notes §14.*

**4.5 Change it.** On the left, set the blockade χ to 0.02: rerun 4.1, the lines overlap and the law becomes
"bad calibration". Set it to 0.2: very clean. Reload to undo.

## Part 5: the memory law (DEV q4, CH q2)

**5.1 k identical pulses.** *Experiments*, "Memory: k identical pulses", DEV qubit 4, amplitude blank (π).
Compared with the same chip without the hidden mode: the k-th pulse works a little less each time (the mode,
excited with probability 25 % per pulse, shifts q4 by 6 MHz). Use π/2 pulses (amplitude = half): the effect is
clearer. On CH: qubit 1.

**5.2 It fades.** "Memory: fading after a pump": two strong off-resonant pulses pump the mode (the qubit stays in
|0>!), then a Ramsey. Short waits: shifted fringes; after a few T1_g (3 µs DEV, 4 µs CH) they come back.

**5.3 Check a non-host.** Do 5.1 on DEV q0: nothing, the two curves overlap. Teaches: one host qubit; the law looks
like miscalibration until pulses are precise.

**5.4 Change it.** Memory field: raise χ_g to 0.03 (DEV `4:0.03:0.016:3`): unmistakable. Set κ to 0.1: almost
every pulse excites the mode. *Notes §14.2.*

## Part 6: the realistic anomalies

**6.1 TLS defect.** *Experiments*, "T1 vs frequency".
- DEV q1: the default range covers 5.21–5.33; a sharp dip at 5.280 GHz (T1 ≈ 0.5 µs there, 2 MHz wide).
- CH q3: the dip is at 5.142, below the default range: set from 5.12 to 5.16.

Elsewhere the curve is flat at the intrinsic T1. *Chip map* numbers: DEV q1's "report T1" is 43.5 µs vs the raw
45: the TLS's tail at flux 0, which a bought report includes because a measurement would. *Notes §15.1, §12.*

> A design question to think about: `set_flux` is an instantaneous step, so *crossing* the TLS on the way to a
> swap costs nothing; only *parking* at its frequency does. The defect bites only teams that park or sweep there.

**6.2 Readout decay.** *Readout*, DEV q3 (CH q0): the |1> cloud has a streak towards |0>: shots where |1> decayed
during the 800 ns readout. Assignment matrix: P(0|1) ≈ 10 % vs P(1|0) ≈ 1 %. Teaches: an asymmetric readout error
that is not the qubit's T1 during the circuit. *Notes §15.2.*

**6.3 The red herring.** Run every anomaly experiment above on DEV q0 / CH q2: nothing. Teams that "find"
something there lose discovery points.

## Part 7: the whole chip and the task

**7.1 Textbook GHZ.** *Circuit*, "Textbook GHZ5 (the scorer's F_base circuit)", Run.
DEV: fidelity 0.2086; CH: 0.2746 (the note above the box shows the f_base from the file: they match). Look at
"Most likely joint states": far from 50 % |00000> + 50 % |11111>.

**7.2 Which law breaks it.** Clear the blockade field, Run again: ~0.82 (DEV) / ~0.71 (CH). Then clear the memory
too: ~0.89 / ~0.92. Then set every T1/T2 blank: 0.958 / 0.988 (the rest: ZZ and exchange phases during the ~800 ns).
Teaches: the blockade is what kills the textbook circuit; a winning team must route around it.

**7.3 Why the blockade breaks it.** In the CH circuit, find the pulses on q3 after q0 has been rotated: q0 is
partly in |1>, so q3's line is partly at f3 + 20 MHz, and a pulse at f3 only fully rotates the |0>-part of q0.
And q1 (the memory host) sits in superposition for the rest of the circuit after its first pulse: in the shots
where the pulse excited the mode, its phase runs at 8 MHz.

**7.4 Try to beat 0.5 (the real challenge).** Edit the CH circuit by hand, for example: for each pulse on a
blockaded qubit whose partner may be excited, add a second pulse at line + χ (one hits when the partner is |0>,
the other when it is |1>), or reorder the CNOT tree so a blockaded qubit is rotated before its partner is
excited. Anything above 0.5 scores. This is a preview of the reference notebooks.

**7.5 Long circuits.** "π then 30 µs idle": decoherence on every qubit at once; note the run time stays short
(exact free evolution, Notes §9).

## Part 8: knobs that teach the numerics

- **Exchange cut** (left panel): set 200 with DEV q1 tuned near q4: more transitions become "near"; slower but
  the same physics to ~1e-3. *Notes §7.1.1.*
- **Levels = 2**: leakage disappears entirely (rerun 2.1). *Notes §2.*
- **Isolate yes/no** in sweeps: "yes" simulates only the qubit(s) involved, "no" the full chip; differences
  = effects of the neighbours (the blockade needs "no", or the control/partner must be in the isolated set).
